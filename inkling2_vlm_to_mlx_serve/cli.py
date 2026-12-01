"""Losslessly repack an mlx-vlm Inkling 2 Mini (inkling2_loop) checkpoint
into the mlx-lm / mlx-serve native layout with zero re-quantization.

Supports native NVFP4/MXFP8 + BF16 checkpoints, affine-quantized checkpoints
(`mlx_vlm.convert -q`), and unquantized BF16 checkpoints, along with vision
towers, DSpark MTP draft heads (`mtp.safetensors`), and DFlash2 drafters
(`drafter/`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import stat
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import mlx.core as mx

NVFP4_GLOBAL_UNIT = 6.0 * 448.0  # 2688.0
GIB = 1024**3
MAX_SHARD_GB = 1024.0

MLX_QUANT_MODES = frozenset({"affine", "nvfp4", "mxfp4", "mxfp8"})
VALID_AFFINE_BITS = frozenset({2, 3, 4, 5, 6, 8})
FLOATING_DTYPES = frozenset({mx.bfloat16, mx.float16, mx.float32, mx.float64})

QUANT_LINEAR_SUFFIXES = frozenset({"weight", "bias", "scales", "biases"})
QUANT_EMBED_SUFFIXES = frozenset({"weight", "scales", "biases"})

CTL_MAP = {"attn": "q", "k": "k", "v": "v", "mlp": "mlp"}
CTL_LEAF_MAP = {
    "down_weight": "down_proj.weight",
    "forget_weight": "forget_gate_proj.weight",
    "gain_weight": "message_gate_proj.weight",
}

PASSTHROUGH_EXACT_LAYER_KEYS = frozenset(
    {
        "attention_input.query",
        "mlp_input.query",
        "input_layernorm.weight",
        "q_input_layernorm.weight",
        "k_input_layernorm.weight",
        "v_input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.k_sconv.static_weight",
        "self_attn.v_sconv.static_weight",
    }
)

PASSTHROUGH_LINEAR_MODULES = frozenset(
    {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.r_proj",
        "self_attn.gate_proj",
        "self_attn.sink_proj",
        "self_attn.k_sconv.weight_proj",
        "self_attn.v_sconv.weight_proj",
    }
)

# Backwards-compatible alias of BF16 .weight keys plus exact passthrough keys.
PASSTHROUGH_LAYER_KEYS = PASSTHROUGH_EXACT_LAYER_KEYS | frozenset(
    f"{mod}.weight" for mod in PASSTHROUGH_LINEAR_MODULES
)

DIRECT_LAYER_RENAMES = {
    "attn_sconv.conv.weight": "post_attention_convolution.conv1d.weight",
    "mlp_sconv.conv.weight": "post_mlp_convolution.conv1d.weight",
    "self_attn.q_scale": "self_attn.q_l2_clip.scale",
    "self_attn.rel_scale": "self_attn.rel_l2_clip.scale",
    "self_attn.rel_proj": "self_attn.rel_logits_proj.proj",
    "self_attn.k_sconv.conv.weight": "self_attn.k_sconv.conv1d.weight",
    "self_attn.v_sconv.conv.weight": "self_attn.v_sconv.conv1d.weight",
    "mlp.gate_weight": "mlp.gate.weight",
    "mlp.e_score_correction_bias": "mlp.gate.e_score_correction_bias",
}

ASSET_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tiktoken",
)


def _is_canonical_index(token: str) -> bool:
    """Return True iff token is a canonical non-negative ASCII integer ('0', '1', ...)."""
    return (
        bool(token)
        and token.isascii()
        and token.isdigit()
        and (token == "0" or not token.startswith("0"))
    )


def _lexical_path(path: Path) -> Path:
    """Resolve parents while preserving a leaf symlink name when possible."""
    if path.name in ("", ".", ".."):
        return path.resolve()
    return path.parent.resolve() / path.name


def _path_variants(path: Path) -> set[Path]:
    """Return resolved and parent-resolved lexical forms of a path."""
    return {path.resolve(), _lexical_path(path)}


def _paths_overlap(a: Path, b: Path) -> bool:
    """Return True if a and b are equal or one is an ancestor of the other."""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def validate_no_path_overlap(
    src: Path, dst: Path, *, label: str = "Source"
) -> None:
    """Reject equal, parent, or child overlap between src and dst."""
    src_variants = _path_variants(src)
    dst_variants = _path_variants(dst)
    for s in src_variants:
        for d in dst_variants:
            if _paths_overlap(s, d):
                raise ValueError(
                    f"{label} ({src}) and destination ({dst}) overlap "
                    f"({s} vs {d}). Choose a disjoint --dst path."
                )


def validate_shard_gb(shard_gb: float) -> int:
    """Validate --shard-gb and return max shard size in bytes."""
    if isinstance(shard_gb, bool) or not isinstance(shard_gb, (int, float)):
        raise ValueError(f"--shard-gb must be a finite positive number, got {shard_gb!r}")
    if not math.isfinite(shard_gb) or shard_gb <= 0.0:
        raise ValueError(
            f"--shard-gb must be a finite number > 0, got {shard_gb!r}"
        )
    if shard_gb > MAX_SHARD_GB:
        raise ValueError(
            f"--shard-gb must be <= {MAX_SHARD_GB:g} GiB, got {shard_gb!r}"
        )
    max_bytes = int(shard_gb * GIB)
    if max_bytes < 1:
        raise ValueError(
            f"--shard-gb ({shard_gb!r}) is too small (rounds to < 1 byte)."
        )
    return max_bytes


def _lstat_if_exists(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _ensure_not_special_file(path: Path, *, role: str) -> os.stat_result | None:
    st = _lstat_if_exists(path)
    if st is None:
        return None
    mode = st.st_mode
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
        raise ValueError(f"Refusing to operate on special file ({role}): {path}")
    return st


def _validate_target_path_writable(dst: Path, *, overwrite: bool) -> None:
    """Validate destination type and --overwrite flag before any mutation."""
    target = _lexical_path(dst)
    st = _ensure_not_special_file(target, role="destination")
    if st is not None:
        if not overwrite:
            raise FileExistsError(
                f"Destination {dst} already exists. Pass --overwrite to replace it."
            )
    # Also ensure no existing ancestor of target is a non-directory file.
    for ancestor in target.parents:
        ast = _lstat_if_exists(ancestor)
        if ast is None:
            continue
        if stat.S_ISLNK(ast.st_mode):
            if not ancestor.exists():
                raise FileNotFoundError(
                    f"Destination parent contains broken symlink: {ancestor}"
                )
            if not ancestor.is_dir():
                raise NotADirectoryError(
                    f"Destination parent is not a directory: {ancestor}"
                )
        elif not stat.S_ISDIR(ast.st_mode):
            raise NotADirectoryError(
                f"Destination parent is not a directory: {ancestor}"
            )
        break


def _validate_readable_entry(path: Path, *, label: str) -> None:
    """Validate a file or directory tree contains no broken symlinks or special files."""
    if path.is_symlink() and not path.exists():
        raise FileNotFoundError(f"Broken symlink in {label}: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    st = os.stat(path)
    if stat.S_ISREG(st.st_mode):
        return
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Unsupported special file in {label}: {path}")

    resolved = path.resolve()
    for root, dirs, files in os.walk(resolved, followlinks=False):
        root_p = Path(root)
        for name in dirs + files:
            entry = root_p / name
            if entry.is_symlink() and not entry.exists():
                raise FileNotFoundError(
                    f"Broken symlink inside {label} directory: {entry}"
                )
            est = os.stat(entry)
            if not (stat.S_ISREG(est.st_mode) or stat.S_ISDIR(est.st_mode)):
                raise ValueError(
                    f"Unsupported special file inside {label} directory: {entry}"
                )


def _load_json_dict(path: Path) -> dict[str, Any]:
    """Load a JSON file and require a top-level object, with filename context."""
    if path.is_symlink() and not path.exists():
        raise FileNotFoundError(f"Broken symlink: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in {path}, got {type(data).__name__}"
        )
    return data


def interleave_gate_up(
    gate: mx.array, up: mx.array, *, context: str = ""
) -> mx.array:
    """Exact inverse of mlx_vlm._split_gate_up: rows alternate [gate, up]."""
    prefix = f"{context}: " if context else ""
    if gate.ndim < 2 or up.ndim < 2:
        raise ValueError(
            f"{prefix}expected tensors with at least 2 dimensions for gate/up "
            f"interleave, got shapes {gate.shape} and {up.shape}"
        )
    if gate.shape != up.shape:
        raise ValueError(f"{prefix}gate/up shape mismatch: {gate.shape} vs {up.shape}")
    if gate.dtype != up.dtype:
        raise ValueError(f"{prefix}gate/up dtype mismatch: {gate.dtype} vs {up.dtype}")
    lead = gate.shape[:-2]
    inter, width = gate.shape[-2], gate.shape[-1]
    stacked = mx.stack([gate, up], axis=-2)  # (*lead, inter, 2, width)
    return mx.contiguous(stacked.reshape(*lead, inter * 2, width))


def map_key(key: str) -> str | None:
    """Map an mlx-vlm Inkling 2 key to mlx-lm / mlx-serve naming.

    Returns None for routed switch_mlp tensors handled in the expert pass.
    """
    if key.startswith("language_model.lm_head."):
        suffix = key[len("language_model.lm_head.") :]
        if suffix in QUANT_LINEAR_SUFFIXES:
            return f"lm_head.{suffix}"
        raise ValueError(f"Unmapped lm_head key: {key}")

    if key.startswith("language_model.model.embed_tokens."):
        suffix = key[len("language_model.model.embed_tokens.") :]
        if suffix in QUANT_EMBED_SUFFIXES:
            return f"model.language_model.embed_tokens.{suffix}"
        raise ValueError(f"Unmapped embed_tokens key: {key}")

    if key in (
        "language_model.model.embed_norm.weight",
        "language_model.model.norm.weight",
        "language_model.model.final_input.query",
    ):
        return "model.language_model." + key[len("language_model.model.") :]

    if key == "language_model.model.message_queries":
        return "model.language_model.message_input.query"

    if key.startswith("language_model.model.layers."):
        rest = key[len("language_model.model.layers.") :]
        parts = rest.split(".", 1)
        if len(parts) != 2 or not parts[1]:
            raise ValueError(
                f"Malformed layer key (expected layers.<idx>.<subkey>): {key}"
            )
        layer, sub = parts
        if not _is_canonical_index(layer):
            raise ValueError(
                f"Invalid layer index {layer!r} in checkpoint key: {key}"
            )
        out_prefix = f"model.language_model.layers.{layer}."

        if sub.startswith("mlp.switch_mlp."):
            leaf = sub[len("mlp.switch_mlp.") :]
            if not leaf or "." not in leaf:
                raise ValueError(f"Malformed switch_mlp key: {key}")
            return None

        if sub in PASSTHROUGH_EXACT_LAYER_KEYS:
            return out_prefix + sub

        if "." in sub:
            mod, suffix = sub.rsplit(".", 1)
            if mod in PASSTHROUGH_LINEAR_MODULES and suffix in QUANT_LINEAR_SUFFIXES:
                return out_prefix + sub

        if sub in DIRECT_LAYER_RENAMES:
            return out_prefix + DIRECT_LAYER_RENAMES[sub]

        if sub.startswith("controllers."):
            ctl_parts = sub.split(".")
            if len(ctl_parts) != 3:
                raise ValueError(
                    f"Malformed controller key (expected controllers.<name>.<leaf>): {key}"
                )
            _, ctl_name, leaf = ctl_parts
            mapped_ctl = CTL_MAP.get(ctl_name)
            if mapped_ctl is None:
                raise ValueError(
                    f"Unknown controller {ctl_name!r} in checkpoint key: {key}"
                )
            mapped_leaf = CTL_LEAF_MAP.get(leaf)
            if mapped_leaf is None:
                raise ValueError(
                    f"Unknown controller weight {leaf!r} in checkpoint key: {key}"
                )
            return f"{out_prefix}{mapped_ctl}_message_gate.{mapped_leaf}"

        raise ValueError(f"Unmapped language model key: {key}")

    if key.startswith("vision_tower."):
        sub = key[len("vision_tower.") :]
        if not sub:
            raise ValueError(f"Malformed vision_tower key: {key}")
        if sub == "embeddings.position_embedding":
            return "model.vision_tower.embeddings.position_embedding.weight"
        if sub == "proj_in" or sub == "proj_out":
            raise ValueError(f"Malformed vision_tower projector key: {key}")
        if sub.startswith("proj_in."):
            suffix = sub[len("proj_in.") :]
            if not suffix:
                raise ValueError(f"Malformed vision_tower projector key: {key}")
            return "model.vision_tower.merger.linear_1." + suffix
        if sub.startswith("proj_out."):
            suffix = sub[len("proj_out.") :]
            if not suffix:
                raise ValueError(f"Malformed vision_tower projector key: {key}")
            return "model.vision_tower.merger.linear_2." + suffix
        if sub.startswith("layers."):
            vrest = sub[len("layers.") :]
            vparts = vrest.split(".", 1)
            if len(vparts) != 2 or not vparts[1]:
                raise ValueError(
                    f"Malformed vision_tower layer key: {key}"
                )
            if not _is_canonical_index(vparts[0]):
                raise ValueError(
                    f"Invalid vision_tower layer index {vparts[0]!r} in key: {key}"
                )
        return "model.vision_tower." + sub

    raise ValueError(f"Unmapped checkpoint key: {key}")


def _validate_shard_relpath(src: Path, name: str, index_path: Path) -> Path:
    """Validate that a shard path in index.json stays inside src and exists.

    Allows HuggingFace cache-style leaf symlinks (e.g. `model-00001.safetensors ->
    ../../blobs/<hash>`) while blocking path traversal (`../`, absolute paths,
    and escaping directory symlinks).
    """
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"Invalid shard filename {name!r} in {index_path} (expected non-empty string)"
        )
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(
            f"Shard path {name!r} in {index_path} escapes source directory {src}"
        )
    cand = src / rel
    if not cand.parent.resolve().is_relative_to(src):
        raise ValueError(
            f"Shard path {name!r} in {index_path} resolves outside source directory {src}"
        )
    if cand.is_symlink() and not cand.exists():
        raise FileNotFoundError(
            f"Broken symlink for shard {name!r} referenced by {index_path}: {cand}"
        )
    if not cand.is_file():
        raise FileNotFoundError(
            f"Missing safetensors shard {name!r} referenced by {index_path}: {cand}"
        )
    st = os.stat(cand)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Shard path is not a regular file: {cand}")
    return cand


def find_source_shards(src: Path) -> list[Path]:
    src = src.resolve()
    index_path = src / "model.safetensors.index.json"
    if index_path.is_symlink() and not index_path.exists():
        raise FileNotFoundError(f"Broken symlink: {index_path}")
    if index_path.exists():
        if not index_path.is_file():
            raise ValueError(f"Expected regular file at {index_path}")
        index_data = _load_json_dict(index_path)
        if "weight_map" not in index_data:
            raise ValueError(f"Missing 'weight_map' in {index_path}")
        weight_map = index_data["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(
                f"Expected non-empty 'weight_map' object in {index_path}"
            )
        shard_names: set[str] = set()
        for tensor_name, shard_name in weight_map.items():
            if not isinstance(tensor_name, str) or not tensor_name:
                raise ValueError(
                    f"Invalid tensor name {tensor_name!r} in {index_path}"
                )
            if not isinstance(shard_name, str) or not shard_name:
                raise ValueError(
                    f"Invalid shard filename {shard_name!r} for tensor "
                    f"{tensor_name!r} in {index_path}"
                )
            shard_names.add(shard_name)
        return [
            _validate_shard_relpath(src, name, index_path)
            for name in sorted(shard_names)
        ]

    single = src / "model.safetensors"
    if single.is_symlink() and not single.exists():
        raise FileNotFoundError(f"Broken symlink: {single}")
    if single.exists():
        if not single.is_file() or not stat.S_ISREG(os.stat(single).st_mode):
            raise ValueError(f"Expected regular file at {single}")
        return [single]

    raise FileNotFoundError(
        f"No model.safetensors.index.json or model.safetensors found in {src}"
    )


def _check_mtp_candidate(cand: Path) -> Path | None:
    if cand.is_symlink() and not cand.exists():
        raise FileNotFoundError(f"Broken symlink at MTP weights path: {cand}")
    if cand.exists():
        if not cand.is_file() or not stat.S_ISREG(os.stat(cand).st_mode):
            raise ValueError(f"Expected regular file at MTP weights path: {cand}")
        return _lexical_path(cand)
    return None


def find_mtp_weights(
    src: Path,
    *,
    mtp_path: Path | None = None,
    src_raw: Path | None = None,
) -> Path | None:
    """Locate DSpark MTP draft weights via --mtp, inside src, or sibling <src>-mtp."""
    if mtp_path is not None:
        explicit = mtp_path.expanduser()
        if explicit.is_symlink() and not explicit.exists():
            raise FileNotFoundError(f"Broken symlink at --mtp path: {explicit}")
        if not explicit.exists():
            raise FileNotFoundError(f"--mtp path does not exist: {explicit}")
        if explicit.is_dir():
            for name in ("model.safetensors", "mtp.safetensors"):
                found = _check_mtp_candidate(explicit / name)
                if found is not None:
                    return found
            raise FileNotFoundError(
                f"No model.safetensors or mtp.safetensors found inside --mtp directory: {explicit}"
            )
        if explicit.is_file() and stat.S_ISREG(os.stat(explicit).st_mode):
            return _lexical_path(explicit)
        raise ValueError(f"Unsupported special file at --mtp path: {explicit}")

    src_res = src.resolve()
    mtp_dir = src_res / "mtp"
    if mtp_dir.is_symlink() and not mtp_dir.exists():
        raise FileNotFoundError(f"Broken symlink at MTP directory: {mtp_dir}")

    candidates: list[Path] = [
        src_res / "mtp" / "model.safetensors",
        src_res / "mtp.safetensors",
    ]

    # mlx_vlm.convert --mtp defaults to sibling <mlx_path>-mtp/model.safetensors.
    sibling_roots: list[Path] = []
    if src_raw is not None:
        lex = _lexical_path(src_raw.expanduser())
        if lex.name:
            sibling_roots.append(lex.parent / f"{lex.name}-mtp")
    if src_res.name:
        sib = src_res.parent / f"{src_res.name}-mtp"
        if sib not in sibling_roots:
            sibling_roots.append(sib)

    for sib_dir in sibling_roots:
        if sib_dir.is_symlink() and not sib_dir.exists():
            raise FileNotFoundError(f"Broken symlink at sibling MTP directory: {sib_dir}")
        candidates.append(sib_dir / "model.safetensors")

    for cand in candidates:
        found = _check_mtp_candidate(cand)
        if found is not None:
            return found
    return None


def find_drafter_dir(src: Path) -> Path | None:
    """Locate a bundled DFlash2 `drafter/` directory in src, if present."""
    cand = src.resolve() / "drafter"
    if cand.is_symlink() and not cand.exists():
        raise FileNotFoundError(f"Broken symlink at drafter directory: {cand}")
    if not cand.exists():
        return None
    _validate_readable_entry(cand, label="drafter")
    if not cand.is_dir():
        raise ValueError(f"Expected directory at {cand}, found file")
    return cand


def _infer_tensor_quant_params(
    prefix: str,
    weight: mx.array,
    scales: mx.array,
    *,
    biases: mx.array | None = None,
    hint_cfg: dict[str, Any] | None = None,
    fallback_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer (group_size, bits, mode) for a quantized tensor from geometry + config hints."""
    if weight.ndim < 2 or scales.ndim < 2:
        raise ValueError(
            f"Quantized tensor {prefix!r} must have ndim >= 2, got "
            f"weight={weight.shape}, scales={scales.shape}"
        )
    w_cols = int(weight.shape[-1])
    s_cols = int(scales.shape[-1])
    if w_cols <= 0 or s_cols <= 0 or (w_cols * 32) % s_cols != 0:
        raise ValueError(
            f"Incompatible quantized weight/scales shapes for {prefix!r}: "
            f"weight={weight.shape}, scales={scales.shape}"
        )
    ratio = (w_cols * 32) // s_cols  # bits * group_size

    if scales.dtype == mx.uint8:
        if biases is not None:
            raise ValueError(
                f"FP-quantized tensor {prefix!r} has uint8 scales with unexpected .biases"
            )
        if ratio == 64:
            return {"group_size": 16, "bits": 4, "mode": "nvfp4"}
        if ratio == 128:
            return {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        if ratio == 256:
            return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
        raise ValueError(
            f"Cannot infer FP quantization mode for {prefix!r}: "
            f"bits*group_size={ratio} (weight={weight.shape}, scales={scales.shape})"
        )

    # Affine quantization (floating scales)
    def _extract_affine(cfg_obj: Any) -> tuple[int, int] | None:
        if not isinstance(cfg_obj, dict):
            return None
        mode = cfg_obj.get("mode", "affine")
        if mode != "affine":
            return None
        gs = cfg_obj.get("group_size")
        bits = cfg_obj.get("bits")
        if (
            isinstance(gs, int)
            and not isinstance(gs, bool)
            and isinstance(bits, int)
            and not isinstance(bits, bool)
            and gs > 0
            and bits in VALID_AFFINE_BITS
            and gs * bits == ratio
        ):
            return gs, bits
        return None

    for candidate_cfg in (
        hint_cfg.get(prefix) if isinstance(hint_cfg, dict) else None,
        hint_cfg,
        fallback_cfg.get(prefix) if isinstance(fallback_cfg, dict) else None,
        fallback_cfg,
    ):
        extracted = _extract_affine(candidate_cfg)
        if extracted is not None:
            return {
                "group_size": extracted[0],
                "bits": extracted[1],
                "mode": "affine",
            }

    # Try preferred group sizes (hinted group_size first, then standard MLX defaults).
    gs_candidates: list[int] = []
    for candidate_cfg in (hint_cfg, fallback_cfg):
        if isinstance(candidate_cfg, dict):
            gs = candidate_cfg.get("group_size")
            if isinstance(gs, int) and not isinstance(gs, bool) and gs > 0:
                if gs not in gs_candidates:
                    gs_candidates.append(gs)
    for gs in (64, 32, 128):
        if gs not in gs_candidates:
            gs_candidates.append(gs)

    for gs in gs_candidates:
        if ratio % gs == 0 and (ratio // gs) in VALID_AFFINE_BITS:
            return {"group_size": gs, "bits": ratio // gs, "mode": "affine"}

    raise ValueError(
        f"Cannot infer affine quantization parameters for {prefix!r}: "
        f"bits*group_size={ratio} (weight={weight.shape}, scales={scales.shape})"
    )


def _inspect_safetensors_quantization(
    weights_path: Path,
    *,
    fallback_quant_cfg: dict[str, Any] | None = None,
) -> tuple[bool, int]:
    """Return (is_quantized, quantized_layer_count) for a drafter safetensors file.

    Validates that non-floating weights have matching `.scales` tensors, that
    quantization parameters can be inferred, and that no stray `.scales`/`.biases`
    exist without a base `.weight`.
    """
    tensors = mx.load(str(weights_path))
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError(f"Empty or invalid safetensors file: {weights_path}")

    scale_prefixes: set[str] = set()
    bias_prefixes: set[str] = set()
    for key in tensors:
        if key.endswith(".scales"):
            scale_prefixes.add(key[: -len(".scales")])
        elif key.endswith(".biases"):
            bias_prefixes.add(key[: -len(".biases")])

    orphan_biases = bias_prefixes - scale_prefixes
    if orphan_biases:
        raise ValueError(
            f"Drafter file {weights_path} has .biases without .scales: "
            f"{sorted(orphan_biases)}"
        )

    hint_cfg: dict[str, Any] | None = None
    sibling_cfg = weights_path.parent / "config.json"
    if sibling_cfg.is_file():
        try:
            scfg = _load_json_dict(sibling_cfg)
            q = scfg.get("quantization") or scfg.get("quantization_config")
            if isinstance(q, dict):
                hint_cfg = q
        except (OSError, ValueError):
            hint_cfg = None

    for prefix in sorted(scale_prefixes):
        w_key = f"{prefix}.weight"
        if w_key not in tensors:
            raise ValueError(
                f"Drafter file {weights_path} has {prefix}.scales without {w_key}"
            )
        _infer_tensor_quant_params(
            prefix,
            tensors[w_key],
            tensors[f"{prefix}.scales"],
            biases=tensors.get(f"{prefix}.biases"),
            hint_cfg=hint_cfg,
            fallback_cfg=fallback_quant_cfg,
        )

    for key, val in tensors.items():
        if key.endswith((".scales", ".biases", ".global_scale")):
            continue
        if val.dtype not in FLOATING_DTYPES:
            if key.endswith(".weight"):
                prefix = key[: -len(".weight")]
                if prefix in scale_prefixes:
                    continue
            raise ValueError(
                f"Drafter file {weights_path} contains non-floating tensor "
                f"{key!r} ({val.dtype}) without matching .scales"
            )

    return bool(scale_prefixes), len(scale_prefixes)


def dequantize_drafter_weights(
    weights_path: Path,
    *,
    fallback_quant_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, mx.array], int]:
    """Dequantize all quantized layers in a drafter safetensors file to BF16."""
    tensors = mx.load(str(weights_path))
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError(f"Empty or invalid safetensors file: {weights_path}")

    hint_cfg: dict[str, Any] | None = None
    sibling_cfg = weights_path.parent / "config.json"
    if sibling_cfg.is_file():
        try:
            scfg = _load_json_dict(sibling_cfg)
            q = scfg.get("quantization") or scfg.get("quantization_config")
            if isinstance(q, dict):
                hint_cfg = q
        except (OSError, ValueError):
            hint_cfg = None

    scale_prefixes = sorted(
        k[: -len(".scales")] for k in tensors if k.endswith(".scales")
    )
    scale_prefix_set = set(scale_prefixes)

    out: dict[str, mx.array] = {}
    for prefix in scale_prefixes:
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.scales"
        b_key = f"{prefix}.biases"
        gs_key = f"{prefix}.global_scale"
        if w_key not in tensors:
            raise ValueError(
                f"Drafter file {weights_path} has {s_key} without {w_key}"
            )
        w = tensors[w_key]
        sc = tensors[s_key]
        bi = tensors.get(b_key)
        gs = tensors.get(gs_key)
        qp = _infer_tensor_quant_params(
            prefix,
            w,
            sc,
            biases=bi,
            hint_cfg=hint_cfg,
            fallback_cfg=fallback_quant_cfg,
        )
        out[w_key] = mx.dequantize(
            w,
            sc,
            biases=bi,
            group_size=qp["group_size"],
            bits=qp["bits"],
            mode=qp["mode"],
            global_scale=gs,
            dtype=mx.bfloat16,
        )

    consumed: set[str] = set()
    for prefix in scale_prefix_set:
        consumed.add(f"{prefix}.weight")
        consumed.add(f"{prefix}.scales")
        consumed.add(f"{prefix}.biases")
        consumed.add(f"{prefix}.global_scale")

    for key, val in tensors.items():
        if key in consumed:
            continue
        if val.dtype not in FLOATING_DTYPES:
            raise ValueError(
                f"Drafter file {weights_path} contains unquantizable non-floating "
                f"tensor {key!r} ({val.dtype})"
            )
        out[key] = val

    return out, len(scale_prefixes)


def _normalize_nvfp4_outer_scale(
    expert_dict: dict[str, mx.array],
    proj: str,
    num_experts: int,
    layer_idx: int,
) -> mx.array | None:
    """Convert weight_scale_2 or weight_global_scale into 1-D (E,) float32 global_scale."""
    k_s2 = f"{proj}.weight_scale_2"
    k_gs = f"{proj}.weight_global_scale"
    has_s2 = k_s2 in expert_dict
    has_gs = k_gs in expert_dict
    if has_s2 and has_gs:
        raise ValueError(
            f"Layer {layer_idx}: {proj} defines both weight_scale_2 and weight_global_scale"
        )
    if not has_s2 and not has_gs:
        return None

    key = k_gs if has_gs else k_s2
    raw_s = expert_dict.pop(key)

    valid_shape = (
        raw_s.size == 1
        or (
            raw_s.ndim >= 1
            and raw_s.shape[0] == num_experts
            and raw_s.size == num_experts
        )
    )
    if not valid_shape:
        raise ValueError(
            f"Layer {layer_idx}: {key} has invalid shape {raw_s.shape} "
            f"(size={raw_s.size}), expected scalar/size-1 or ({num_experts},)"
        )

    s_f32 = mx.contiguous(
        mx.broadcast_to(raw_s.astype(mx.float32).reshape(-1), (num_experts,))
    )
    mx.eval(s_f32)
    if not bool(mx.all(mx.isfinite(s_f32)).item()):
        raise ValueError(f"Layer {layer_idx}: {key} contains non-finite value(s)")

    if has_gs:
        if not bool(mx.all(s_f32 != 0.0).item()):
            raise ValueError(f"Layer {layer_idx}: {key} contains zero value(s)")
        global_scale = mx.contiguous(NVFP4_GLOBAL_UNIT / s_f32)
    else:
        global_scale = mx.contiguous(s_f32 * NVFP4_GLOBAL_UNIT)

    mx.eval(global_scale)
    if not bool(mx.all(mx.isfinite(global_scale)).item()):
        raise ValueError(
            f"Layer {layer_idx}: {key} overflowed to non-finite global_scale"
        )
    return global_scale


def _extract_source_quant_hint(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Return an MLX-style quantization dict from source config if present."""
    for container in (cfg, cfg.get("text_config")):
        if not isinstance(container, dict):
            continue
        for key in ("quantization", "quantization_config"):
            val = container.get(key)
            if isinstance(val, dict) and "quant_method" not in val:
                return val
    return None


def _sanitize_quant_override(val: Any) -> dict[str, Any] | None:
    if not isinstance(val, dict):
        return None
    gs = val.get("group_size")
    bits = val.get("bits")
    mode = val.get("mode", "affine")
    if (
        not isinstance(gs, int)
        or isinstance(gs, bool)
        or gs <= 0
        or not isinstance(bits, int)
        or isinstance(bits, bool)
        or bits <= 0
        or not isinstance(mode, str)
        or mode not in MLX_QUANT_MODES
    ):
        return None
    if mode == "affine" and bits not in VALID_AFFINE_BITS:
        return None
    return {"group_size": gs, "bits": bits, "mode": mode}


def _build_output_quantization(
    cfg: dict[str, Any], out: dict[str, mx.array]
) -> dict[str, Any] | None:
    """Build a clean MLX quantization block compatible with mlx-serve and mlx-lm#2086.

    Returns None when no output tensors are quantized (pure BF16).
    """
    quant_mods = sorted(
        k[: -len(".scales")] for k in out if k.endswith(".scales")
    )
    if not quant_mods:
        return None

    src_hint = _extract_source_quant_hint(cfg)
    # Build mapped per-layer hints so renamed modules (e.g. language_model.lm_head
    # -> lm_head, vision_tower.proj_in -> model.vision_tower.merger.linear_1)
    # still resolve their source quantization parameters accurately.
    mapped_hint: dict[str, Any] = {}
    if isinstance(src_hint, dict):
        src_top = _sanitize_quant_override(src_hint)
        if src_top is not None:
            mapped_hint.update(src_top)
        for raw_key, raw_val in src_hint.items():
            if not isinstance(raw_val, dict):
                continue
            override = _sanitize_quant_override(raw_val)
            if override is None:
                continue
            try:
                mapped_weight = map_key(f"{raw_key}.weight")
            except ValueError:
                continue
            if mapped_weight is None or not mapped_weight.endswith(".weight"):
                continue
            mapped_hint[mapped_weight[: -len(".weight")]] = override

    mod_params: dict[str, dict[str, Any]] = {}
    non_expert_fp: list[tuple[int, int, str]] = []
    non_expert_affine: list[tuple[int, int, str]] = []
    expert_fp: list[tuple[int, int, str]] = []
    expert_affine: list[tuple[int, int, str]] = []

    for mod in quant_mods:
        w = out.get(f"{mod}.weight")
        sc = out[f"{mod}.scales"]
        bi = out.get(f"{mod}.biases")
        if w is None:
            raise ValueError(f"Output tensor {mod}.scales is missing {mod}.weight")
        qp = _infer_tensor_quant_params(
            mod,
            w,
            sc,
            biases=bi,
            hint_cfg=mapped_hint or src_hint,
        )
        mod_params[mod] = qp
        entry = (qp["group_size"], qp["bits"], qp["mode"])
        is_expert = ".mlp.experts." in mod
        if qp["mode"] == "affine":
            if is_expert:
                expert_affine.append(entry)
            else:
                non_expert_affine.append(entry)
        else:
            if is_expert:
                expert_fp.append(entry)
            else:
                non_expert_fp.append(entry)

    # Choose top-level quantization params compatible with BOTH mlx-serve
    # (params.zig requires non-affine top-level if any non-expert linear uses
    # uint8 fp scales; plugin.zig solves uint8 expert banks by geometry either way)
    # and mlx-lm#2086 (infer_quant_config solves every layer by geometry).
    fp_priority = {"nvfp4": 0, "mxfp4": 1, "mxfp8": 2}
    if non_expert_fp:
        counts = Counter(non_expert_fp)
        top_gs, top_bits, top_mode = min(
            counts, key=lambda x: (-counts[x], fp_priority.get(x[2], 99))
        )
    elif non_expert_affine:
        src_top = _sanitize_quant_override(src_hint)
        if (
            src_top is not None
            and src_top["mode"] == "affine"
            and (src_top["group_size"], src_top["bits"], "affine") in non_expert_affine
        ):
            top_gs, top_bits, top_mode = (
                src_top["group_size"],
                src_top["bits"],
                "affine",
            )
        else:
            top_gs, top_bits, top_mode = Counter(non_expert_affine).most_common(1)[0][0]
    elif expert_affine:
        top_gs, top_bits, top_mode = Counter(expert_affine).most_common(1)[0][0]
    else:
        # Pure BF16 dense + FP experts (NVFP4 / MXFP4 / MXFP8): prefer NVFP4 if present.
        top_gs, top_bits, top_mode = min(
            set(expert_fp), key=lambda x: fp_priority.get(x[2], 99)
        )

    quant_block: dict[str, Any] = {
        "group_size": top_gs,
        "bits": top_bits,
        "mode": top_mode,
    }

    # Emit clean per-layer overrides only for quantized non-expert modules whose
    # actual params differ from top-level defaults (and never for expert banks,
    # stale switch_mlp paths, or modules with .global_scale, since mlx-lm#2086
    # auto-infers expert modes + global_scale=True from weights).
    for mod in quant_mods:
        if ".mlp.experts." in mod or f"{mod}.global_scale" in out:
            continue
        qp = mod_params[mod]
        if (
            qp["group_size"] != top_gs
            or qp["bits"] != top_bits
            or qp["mode"] != top_mode
        ):
            quant_block[mod] = dict(qp)

    return quant_block


def _build_clean_config(
    cfg: dict[str, Any], out: dict[str, mx.array]
) -> dict[str, Any]:
    """Produce a clean config.json compatible with mlx-serve and mlx-lm#2086."""
    clean_cfg = copy.deepcopy(cfg)
    clean_cfg.pop("quantization", None)
    clean_cfg.pop("quantization_config", None)

    for nested_key in ("text_config", "vision_config"):
        nested = clean_cfg.get(nested_key)
        if isinstance(nested, dict):
            nested.pop("quantization", None)
            nested.pop("quantization_config", None)

    quant_block = _build_output_quantization(cfg, out)
    if quant_block is not None:
        clean_cfg["quantization"] = quant_block
        clean_cfg["quantization_config"] = copy.deepcopy(quant_block)

    return clean_cfg


def place_asset(src_path: Path, dst_path: Path, copy: bool) -> None:
    st = _ensure_not_special_file(dst_path, role="asset destination")
    if st is not None:
        if stat.S_ISLNK(st.st_mode) or stat.S_ISREG(st.st_mode):
            dst_path.unlink()
        elif stat.S_ISDIR(st.st_mode):
            shutil.rmtree(dst_path)

    resolved = src_path.resolve()
    if not copy:
        os.symlink(resolved, dst_path)
    elif resolved.is_dir():
        shutil.copytree(resolved, dst_path)
    else:
        shutil.copy2(resolved, dst_path)


def _place_drafter_dir(
    drafter_src: Path,
    drafter_dst: Path,
    *,
    copy_assets: bool,
    is_quantized: bool,
    fallback_quant_cfg: dict[str, Any] | None,
) -> int:
    """Place a DFlash2 drafter/ directory, dequantizing model.safetensors if needed."""
    if not is_quantized:
        place_asset(drafter_src, drafter_dst, copy=copy_assets)
        return 0

    drafter_dst.mkdir(parents=True, exist_ok=True)
    resolved = drafter_src.resolve()
    deq_count = 0
    for child in sorted(resolved.iterdir()):
        dst_child = drafter_dst / child.name
        if child.name == "model.safetensors":
            deq_weights, deq_count = dequantize_drafter_weights(
                child, fallback_quant_cfg=fallback_quant_cfg
            )
            mx.eval(*deq_weights.values())
            mx.save_safetensors(
                str(dst_child), deq_weights, metadata={"format": "mlx"}
            )
            deq_weights.clear()
            mx.clear_cache()
        elif child.name == "config.json":
            dcfg = _load_json_dict(child)
            dcfg.pop("quantization", None)
            dcfg.pop("quantization_config", None)
            dst_child.write_text(
                json.dumps(dcfg, indent=2) + "\n", encoding="utf-8"
            )
        else:
            place_asset(child, dst_child, copy=copy_assets)
    return deq_count


def _atomic_swap_staging(
    staging: Path, dst_target: Path, *, overwrite: bool
) -> None:
    """Atomically move staging into dst_target, restoring prior dst on failure."""
    st = _ensure_not_special_file(dst_target, role="destination")
    if st is not None:
        if not overwrite:
            raise FileExistsError(
                f"Destination {dst_target} already exists. Pass --overwrite to replace it."
            )
        backup_holder = Path(
            tempfile.mkdtemp(
                prefix=f".{dst_target.name}.bak-", dir=dst_target.parent
            )
        )
        backup_path = backup_holder / dst_target.name
        moved_prior = False
        try:
            os.rename(dst_target, backup_path)
            moved_prior = True
            os.rename(staging, dst_target)
        except BaseException:
            if moved_prior and not _lstat_if_exists(dst_target):
                try:
                    os.rename(backup_path, dst_target)
                except OSError:
                    pass
            shutil.rmtree(backup_holder, ignore_errors=True)
            raise
        shutil.rmtree(backup_holder)
    else:
        os.rename(staging, dst_target)


def convert(
    src: Path,
    dst: Path,
    *,
    shard_gb: float = 4.5,
    copy_assets: bool = False,
    dry_run: bool = False,
    overwrite: bool = False,
    mtp: Path | None = None,
) -> None:
    t0 = time.time()
    max_shard_bytes = validate_shard_gb(shard_gb)

    src_raw = src.expanduser()
    dst_raw = dst.expanduser()

    if src_raw.is_symlink() and not src_raw.exists():
        raise FileNotFoundError(f"Broken symlink at source path: {src_raw}")
    if not src_raw.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_raw}")
    src_res = src_raw.resolve()
    if not src_res.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {src_raw}")

    validate_no_path_overlap(src_raw, dst_raw, label="Source")
    if not dry_run:
        _validate_target_path_writable(dst_raw, overwrite=overwrite)

    cfg_path = src_res / "config.json"
    cfg = _load_json_dict(cfg_path)
    model_type = cfg.get("model_type")
    if model_type != "inkling2_loop":
        raise ValueError(
            f"Expected model_type='inkling2_loop' in {cfg_path}, found {model_type!r}"
        )
    text_cfg = cfg.get("text_config")
    if text_cfg is not None and not isinstance(text_cfg, dict):
        raise ValueError(
            f"Expected 'text_config' to be a JSON object in {cfg_path}, "
            f"got {type(text_cfg).__name__}"
        )

    # Validate assets, MTP, and DFlash2 drafter up front before heavy tensor work.
    assets_to_place: list[tuple[str, Path]] = []
    for name in ASSET_FILES:
        asset = src_res / name
        if asset.is_symlink() or asset.exists():
            _validate_readable_entry(asset, label=f"asset '{name}'")
            assets_to_place.append((name, asset))

    fallback_q = _extract_source_quant_hint(cfg)

    mtp_src = find_mtp_weights(src_res, mtp_path=mtp, src_raw=src_raw)
    mtp_quantized = False
    mtp_quant_layers = 0
    if mtp_src is not None:
        validate_no_path_overlap(mtp_src, dst_raw, label="MTP weights")
        mtp_quantized, mtp_quant_layers = _inspect_safetensors_quantization(
            mtp_src, fallback_quant_cfg=fallback_q
        )

    drafter_src = find_drafter_dir(src_res)
    drafter_quantized = False
    drafter_quant_layers = 0
    if drafter_src is not None:
        validate_no_path_overlap(drafter_src, dst_raw, label="Drafter directory")
        drafter_weights = drafter_src / "model.safetensors"
        if drafter_weights.is_file():
            drafter_quantized, drafter_quant_layers = (
                _inspect_safetensors_quantization(
                    drafter_weights, fallback_quant_cfg=fallback_q
                )
            )

    shard_files = find_source_shards(src_res)
    print(f"Source: {src_res} ({len(shard_files)} safetensors shard(s))")

    raw: dict[str, mx.array] = {}
    key_sources: dict[str, str] = {}
    for sf in shard_files:
        loaded = mx.load(str(sf))
        if not isinstance(loaded, dict):
            raise ValueError(f"Unexpected safetensors payload in {sf}")
        for k, v in loaded.items():
            if k in raw:
                raise ValueError(
                    f"Duplicate source tensor key {k!r} found in both "
                    f"{key_sources[k]} and {sf.name}"
                )
            raw[k] = v
            key_sources[k] = sf.name
    if not raw:
        raise ValueError(f"No tensors found in source shards under {src_res}")
    print(f"Loaded {len(raw)} source tensors in {time.time() - t0:.2f}s")

    out: dict[str, mx.array] = {}
    experts: dict[int, dict[str, mx.array]] = {}

    for key in list(raw):
        val = raw.pop(key)
        mapped = map_key(key)
        if mapped is None:
            parts = key.split(".")
            layer_idx = int(parts[3])
            proj_leaf = ".".join(parts[6:])
            layer_experts = experts.setdefault(layer_idx, {})
            if proj_leaf in layer_experts:
                raise ValueError(
                    f"Duplicate expert key {proj_leaf!r} on layer {layer_idx}"
                )
            layer_experts[proj_leaf] = val
        else:
            if mapped in out:
                raise ValueError(f"Duplicate target tensor key: {mapped}")
            out[mapped] = val

    nvfp4_layers = 0
    mxfp_layers = 0
    affine_expert_layers = 0
    bf16_expert_layers = 0

    for layer_idx in sorted(list(experts)):
        e = experts.pop(layer_idx)
        pref = f"model.language_model.layers.{layer_idx}.mlp.experts."

        for req in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
            if req not in e:
                raise ValueError(
                    f"Layer {layer_idx}: missing required expert tensor {req!r}"
                )

        gate_w = e.pop("gate_proj.weight")
        up_w = e.pop("up_proj.weight")
        down_w = e.pop("down_proj.weight")

        if gate_w.ndim != 3 or up_w.ndim != 3 or down_w.ndim != 3:
            raise ValueError(
                f"Layer {layer_idx}: expected 3-D expert weights, got "
                f"gate={gate_w.shape}, up={up_w.shape}, down={down_w.shape}"
            )
        if gate_w.shape[0] != down_w.shape[0]:
            raise ValueError(
                f"Layer {layer_idx}: expert count mismatch between gate_proj "
                f"({gate_w.shape[0]}) and down_proj ({down_w.shape[0]})"
            )
        num_experts = int(gate_w.shape[0])

        out[pref + "gate_up_proj.weight"] = interleave_gate_up(
            gate_w, up_w, context=f"Layer {layer_idx} gate_up_proj.weight"
        )
        out[pref + "down_proj.weight"] = down_w

        has_gate_s = "gate_proj.scales" in e
        has_up_s = "up_proj.scales" in e
        has_down_s = "down_proj.scales" in e
        if has_gate_s != has_up_s:
            raise ValueError(
                f"Layer {layer_idx}: asymmetric gate_proj/up_proj .scales "
                f"(gate={has_gate_s}, up={has_up_s})"
            )
        if has_gate_s:
            out[pref + "gate_up_proj.scales"] = interleave_gate_up(
                e.pop("gate_proj.scales"),
                e.pop("up_proj.scales"),
                context=f"Layer {layer_idx} gate_up_proj.scales",
            )
        if has_down_s:
            out[pref + "down_proj.scales"] = e.pop("down_proj.scales")

        has_gate_b = "gate_proj.biases" in e
        has_up_b = "up_proj.biases" in e
        has_down_b = "down_proj.biases" in e
        if has_gate_b != has_up_b:
            raise ValueError(
                f"Layer {layer_idx}: asymmetric gate_proj/up_proj .biases "
                f"(gate={has_gate_b}, up={has_up_b})"
            )
        if has_gate_b:
            if not has_gate_s:
                raise ValueError(
                    f"Layer {layer_idx}: gate_proj/up_proj .biases present without .scales"
                )
            out[pref + "gate_up_proj.biases"] = interleave_gate_up(
                e.pop("gate_proj.biases"),
                e.pop("up_proj.biases"),
                context=f"Layer {layer_idx} gate_up_proj.biases",
            )
        if has_down_b:
            if not has_down_s:
                raise ValueError(
                    f"Layer {layer_idx}: down_proj.biases present without down_proj.scales"
                )
            out[pref + "down_proj.biases"] = e.pop("down_proj.biases")

        gate_gs = _normalize_nvfp4_outer_scale(e, "gate_proj", num_experts, layer_idx)
        up_gs = _normalize_nvfp4_outer_scale(e, "up_proj", num_experts, layer_idx)
        if (gate_gs is None) != (up_gs is None):
            raise ValueError(
                f"Layer {layer_idx}: asymmetric gate_proj/up_proj NVFP4 outer scale "
                f"(gate={'present' if gate_gs is not None else 'missing'}, "
                f"up={'present' if up_gs is not None else 'missing'})"
            )
        if gate_gs is not None:
            if not has_gate_s:
                raise ValueError(
                    f"Layer {layer_idx}: gate_proj/up_proj NVFP4 outer scale present without .scales"
                )
            max_diff = float(mx.max(mx.abs(gate_gs - up_gs)).item())
            if max_diff != 0.0:
                raise ValueError(
                    f"Layer {layer_idx}: gate_proj/up_proj NVFP4 outer scale mismatch "
                    f"(max diff {max_diff})"
                )
            out[pref + "gate_up_proj.global_scale"] = gate_gs

        down_gs = _normalize_nvfp4_outer_scale(e, "down_proj", num_experts, layer_idx)
        if down_gs is not None:
            if not has_down_s:
                raise ValueError(
                    f"Layer {layer_idx}: down_proj NVFP4 outer scale present without down_proj.scales"
                )
            out[pref + "down_proj.global_scale"] = down_gs

        if e:
            raise ValueError(
                f"Unconsumed expert keys on layer {layer_idx}: {sorted(e)}"
            )

        if gate_gs is not None or down_gs is not None:
            nvfp4_layers += 1
        elif not has_gate_s and not has_down_s:
            bf16_expert_layers += 1
        elif (
            has_gate_s and out[pref + "gate_up_proj.scales"].dtype != mx.uint8
        ) or (
            has_down_s and out[pref + "down_proj.scales"].dtype != mx.uint8
        ):
            affine_expert_layers += 1
        else:
            mxfp_layers += 1

    clean_cfg = _build_clean_config(cfg, out)
    has_vision = any(k.startswith("model.vision_tower.") for k in out)

    expert_parts: list[str] = []
    if nvfp4_layers:
        expert_parts.append(f"{nvfp4_layers} NVFP4")
    if mxfp_layers:
        expert_parts.append(f"{mxfp_layers} MXFP8/MXFP4")
    if affine_expert_layers:
        expert_parts.append(f"{affine_expert_layers} affine")
    if bf16_expert_layers:
        expert_parts.append(f"{bf16_expert_layers} BF16")
    expert_summary = ", ".join(expert_parts) if expert_parts else "0"

    if mtp_src is None:
        mtp_status = "no"
    elif mtp_quantized:
        mtp_status = f"yes (quantized: {mtp_quant_layers} layers -> BF16)"
    else:
        mtp_status = "yes"

    if drafter_src is None:
        drafter_status = "no"
    elif drafter_quantized:
        drafter_status = f"yes (quantized: {drafter_quant_layers} layers -> BF16)"
    else:
        drafter_status = "yes"

    print(
        f"Validated {len(out)} output tensors "
        f"(experts: {expert_summary}; "
        f"vision={'yes' if has_vision else 'no'}, "
        f"mtp={mtp_status}, drafter={drafter_status})"
    )

    if dry_run:
        print("Dry run complete: source layout is compatible. No files written.")
        return

    # Partition shards lazily using tensor.nbytes while popping from `out`
    # so only one shard is materialized in memory at a time.
    shards: list[dict[str, mx.array]] = []
    cur_shard: dict[str, mx.array] = {}
    cur_bytes = 0
    for key in sorted(out):
        tensor = out.pop(key)
        nbytes = int(tensor.nbytes)
        if cur_shard and cur_bytes + nbytes > max_shard_bytes:
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[key] = tensor
        cur_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

    dst_target = _lexical_path(dst_raw)
    dst_target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{dst_target.name}.tmp-", dir=dst_target.parent)
    )
    os.chmod(staging, 0o755)

    try:
        weight_map: dict[str, str] = {}
        total_size = 0
        num_shards = len(shards)
        for idx_s, shard in enumerate(shards, 1):
            fname = f"model-{idx_s:05d}-of-{num_shards:05d}.safetensors"
            fpath = staging / fname
            mx.eval(*shard.values())
            mx.save_safetensors(str(fpath), shard, metadata={"format": "mlx"})
            fsize = fpath.stat().st_size
            total_size += fsize
            num_tensors = len(shard)
            for key in shard:
                weight_map[key] = fname
            shard.clear()
            mx.clear_cache()
            print(f"  Wrote {fname} ({fsize / GIB:.2f} GiB, {num_tensors} tensors)")

        (staging / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        (staging / "config.json").write_text(
            json.dumps(clean_cfg, indent=2) + "\n", encoding="utf-8"
        )

        for name, asset in assets_to_place:
            place_asset(asset, staging / name, copy=copy_assets)

        if mtp_src is not None:
            if mtp_quantized:
                deq_mtp, n_deq = dequantize_drafter_weights(
                    mtp_src, fallback_quant_cfg=fallback_q
                )
                mx.eval(*deq_mtp.values())
                mx.save_safetensors(
                    str(staging / "mtp.safetensors"),
                    deq_mtp,
                    metadata={"format": "mlx"},
                )
                deq_mtp.clear()
                mx.clear_cache()
                print(
                    f"  Dequantized {n_deq} quantized MTP layer(s) to BF16 -> "
                    f"mtp.safetensors (DSpark block drafter)"
                )
            else:
                place_asset(mtp_src, staging / "mtp.safetensors", copy=copy_assets)
                action = "Copied" if copy_assets else "Linked"
                print(f"  {action} mtp.safetensors (DSpark block drafter)")

        if drafter_src is not None:
            n_deq = _place_drafter_dir(
                drafter_src,
                staging / "drafter",
                copy_assets=copy_assets,
                is_quantized=drafter_quantized,
                fallback_quant_cfg=fallback_q,
            )
            if drafter_quantized:
                print(
                    f"  Dequantized {n_deq} quantized DFlash2 layer(s) to BF16 -> drafter/"
                )
            else:
                action = "Copied" if copy_assets else "Linked"
                print(f"  {action} drafter/ (DFlash2 drafter)")

        _atomic_swap_staging(staging, dst_target, overwrite=overwrite)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    print(f"Done in {time.time() - t0:.2f}s -> {dst_target}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Losslessly repack an mlx-vlm Inkling 2 Mini (inkling2_loop) "
            "checkpoint into mlx-serve / mlx-lm native layout."
        )
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Path to the source mlx-vlm Inkling 2 Mini checkpoint directory.",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Output directory (e.g. ~/.mlx-serve/models/<org>/<model>).",
    )
    parser.add_argument(
        "--shard-gb",
        type=float,
        default=4.5,
        help="Target maximum safetensors shard size in GiB (default: 4.5).",
    )
    parser.add_argument(
        "--mtp",
        type=Path,
        default=None,
        help=(
            "Optional path to MTP draft weights (file or directory containing "
            "model.safetensors). Overrides auto-discovery."
        ),
    )
    parser.add_argument(
        "--copy-assets",
        action="store_true",
        help="Copy tokenizer/template/drafter files instead of symlinking them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate source tensor layout and scales without writing output.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite --dst if it already exists.",
    )
    args = parser.parse_args(argv)
    try:
        validate_shard_gb(args.shard_gb)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        convert(
            args.src,
            args.dst,
            shard_gb=args.shard_gb,
            copy_assets=args.copy_assets,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            mtp=args.mtp,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
