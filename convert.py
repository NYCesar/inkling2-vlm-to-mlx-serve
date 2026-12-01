#!/usr/bin/env python3
"""Losslessly repack an mlx-vlm Inkling 2 Mini (inkling2_loop) checkpoint
into the mlx-lm / mlx-serve native layout with zero re-quantization.

Preserves native NVFP4 (layers 0-19), MXFP8 (layers 20-23), BF16/FP32 dense
weights, vision tower, and bundled DSpark MTP draft head (`mtp.safetensors`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx

NVFP4_GLOBAL_UNIT = 6.0 * 448.0  # 2688.0

CTL_MAP = {"attn": "q", "k": "k", "v": "v", "mlp": "mlp"}
CTL_LEAF_MAP = {
    "down_weight": "down_proj.weight",
    "forget_weight": "forget_gate_proj.weight",
    "gain_weight": "message_gate_proj.weight",
}

PASSTHROUGH_LAYER_KEYS = frozenset(
    {
        "attention_input.query",
        "mlp_input.query",
        "input_layernorm.weight",
        "q_input_layernorm.weight",
        "k_input_layernorm.weight",
        "v_input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.r_proj.weight",
        "self_attn.gate_proj.weight",
        "self_attn.sink_proj.weight",
        "self_attn.k_sconv.static_weight",
        "self_attn.k_sconv.weight_proj.weight",
        "self_attn.v_sconv.static_weight",
        "self_attn.v_sconv.weight_proj.weight",
    }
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


def interleave_gate_up(gate: mx.array, up: mx.array) -> mx.array:
    """Exact inverse of mlx_vlm._split_gate_up: rows alternate [gate, up]."""
    if gate.shape != up.shape:
        raise ValueError(f"gate/up shape mismatch: {gate.shape} vs {up.shape}")
    if gate.dtype != up.dtype:
        raise ValueError(f"gate/up dtype mismatch: {gate.dtype} vs {up.dtype}")
    lead = gate.shape[:-2]
    inter, width = gate.shape[-2], gate.shape[-1]
    stacked = mx.stack([gate, up], axis=-2)  # (*lead, inter, 2, width)
    return mx.contiguous(stacked.reshape(*lead, inter * 2, width))


def map_key(key: str) -> str | None:
    """Map an mlx-vlm Inkling 2 key to mlx-lm / mlx-serve naming.

    Returns None for routed switch_mlp tensors handled in the expert pass.
    """
    if key == "language_model.lm_head.weight":
        return "lm_head.weight"

    if key in (
        "language_model.model.embed_tokens.weight",
        "language_model.model.embed_norm.weight",
        "language_model.model.norm.weight",
        "language_model.model.final_input.query",
    ):
        return "model.language_model." + key[len("language_model.model.") :]

    if key == "language_model.model.message_queries":
        return "model.language_model.message_input.query"

    if key.startswith("language_model.model.layers."):
        rest = key[len("language_model.model.layers.") :]
        layer, sub = rest.split(".", 1)
        out_prefix = f"model.language_model.layers.{layer}."

        if sub.startswith("mlp.switch_mlp."):
            return None

        if sub in PASSTHROUGH_LAYER_KEYS:
            return out_prefix + sub

        if sub in DIRECT_LAYER_RENAMES:
            return out_prefix + DIRECT_LAYER_RENAMES[sub]

        if sub.startswith("controllers."):
            _, ctl_name, leaf = sub.split(".", 2)
            return f"{out_prefix}{CTL_MAP[ctl_name]}_message_gate.{CTL_LEAF_MAP[leaf]}"

        raise ValueError(f"Unmapped language model key: {key}")

    if key.startswith("vision_tower."):
        sub = key[len("vision_tower.") :]
        if sub == "embeddings.position_embedding":
            return "model.vision_tower.embeddings.position_embedding.weight"
        if sub == "proj_in.weight":
            return "model.vision_tower.merger.linear_1.weight"
        if sub == "proj_out.weight":
            return "model.vision_tower.merger.linear_2.weight"
        return "model.vision_tower." + sub

    raise ValueError(f"Unmapped checkpoint key: {key}")


def find_source_shards(src: Path) -> list[Path]:
    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        return [src / name for name in sorted(set(weight_map.values()))]
    single = src / "model.safetensors"
    if single.is_file():
        return [single]
    raise FileNotFoundError(
        f"No model.safetensors.index.json or model.safetensors found in {src}"
    )


def find_mtp_weights(src: Path) -> Path | None:
    for rel in ("mtp/model.safetensors", "mtp.safetensors"):
        candidate = src / rel
        if candidate.is_file():
            return candidate.resolve()
    return None


def place_asset(src_path: Path, dst_path: Path, copy: bool) -> None:
    if dst_path.is_symlink() or dst_path.is_file():
        dst_path.unlink()
    elif dst_path.is_dir():
        shutil.rmtree(dst_path)

    resolved = src_path.resolve()
    if not copy:
        os.symlink(resolved, dst_path)
    elif resolved.is_dir():
        shutil.copytree(resolved, dst_path)
    else:
        shutil.copy2(resolved, dst_path)


def convert(
    src: Path,
    dst: Path,
    *,
    shard_gb: float = 4.5,
    copy_assets: bool = False,
    dry_run: bool = False,
    overwrite: bool = False,
) -> None:
    t0 = time.time()
    src = src.expanduser().resolve()
    dst = dst.expanduser()

    cfg_path = src / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_type = cfg.get("model_type")
    if model_type != "inkling2_loop":
        raise ValueError(
            f"Expected model_type='inkling2_loop', found {model_type!r}"
        )

    shard_files = find_source_shards(src)
    print(f"Source: {src} ({len(shard_files)} safetensors shard(s))")

    raw: dict[str, mx.array] = {}
    for sf in shard_files:
        raw.update(mx.load(str(sf)))
    print(f"Loaded {len(raw)} source tensors in {time.time() - t0:.2f}s")

    out: dict[str, mx.array] = {}
    experts: dict[int, dict[str, mx.array]] = {}

    for key, val in raw.items():
        mapped = map_key(key)
        if mapped is None:
            parts = key.split(".")
            layer_idx = int(parts[3])
            proj_leaf = ".".join(parts[6:])
            experts.setdefault(layer_idx, {})[proj_leaf] = val
        else:
            if mapped in out:
                raise ValueError(f"Duplicate target tensor key: {mapped}")
            out[mapped] = val

    nvfp4_layers = 0
    mxfp8_layers = 0
    for layer_idx in sorted(experts):
        e = experts[layer_idx]
        pref = f"model.language_model.layers.{layer_idx}.mlp.experts."

        out[pref + "gate_up_proj.weight"] = interleave_gate_up(
            e.pop("gate_proj.weight"), e.pop("up_proj.weight")
        )
        out[pref + "gate_up_proj.scales"] = interleave_gate_up(
            e.pop("gate_proj.scales"), e.pop("up_proj.scales")
        )

        if "gate_proj.weight_scale_2" in e:
            gs = e.pop("gate_proj.weight_scale_2")
            us = e.pop("up_proj.weight_scale_2")
            max_diff = float(mx.max(mx.abs(gs - us)).item())
            if max_diff != 0.0:
                raise ValueError(
                    f"Layer {layer_idx}: gate_proj/up_proj weight_scale_2 mismatch ({max_diff})"
                )
            out[pref + "gate_up_proj.global_scale"] = (
                gs.astype(mx.float32) * NVFP4_GLOBAL_UNIT
            )
            nvfp4_layers += 1
        else:
            mxfp8_layers += 1

        out[pref + "down_proj.weight"] = e.pop("down_proj.weight")
        out[pref + "down_proj.scales"] = e.pop("down_proj.scales")
        if "down_proj.weight_scale_2" in e:
            out[pref + "down_proj.global_scale"] = (
                e.pop("down_proj.weight_scale_2").astype(mx.float32)
                * NVFP4_GLOBAL_UNIT
            )

        if e:
            raise ValueError(
                f"Unconsumed expert keys on layer {layer_idx}: {sorted(e)}"
            )

    mtp_src = find_mtp_weights(src)
    has_vision = any(k.startswith("model.vision_tower.") for k in out)
    print(
        f"Validated {len(out)} output tensors "
        f"({nvfp4_layers} NVFP4 expert layers, {mxfp8_layers} MXFP8/unscaled layers, "
        f"vision={'yes' if has_vision else 'no'}, "
        f"mtp={'yes' if mtp_src else 'no'})"
    )

    if dry_run:
        print("Dry run complete: source layout is compatible. No files written.")
        return

    if dst.exists() or dst.is_symlink():
        if not overwrite:
            raise FileExistsError(
                f"Destination {dst} already exists. Pass --overwrite to replace it."
            )
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    del raw
    mx.eval(*out.values())

    max_shard_bytes = max(int(shard_gb * (1024**3)), 1)
    shards: list[dict[str, mx.array]] = [{}]
    cur_bytes = 0
    for key in sorted(out):
        tensor = out[key]
        nbytes = tensor.nbytes
        if cur_bytes + nbytes > max_shard_bytes and shards[-1]:
            shards.append({})
            cur_bytes = 0
        shards[-1][key] = tensor
        cur_bytes += nbytes

    weight_map: dict[str, str] = {}
    total_size = 0
    num_shards = len(shards)
    for idx_s, shard in enumerate(shards, 1):
        fname = f"model-{idx_s:05d}-of-{num_shards:05d}.safetensors"
        fpath = dst / fname
        mx.save_safetensors(str(fpath), shard, metadata={"format": "mlx"})
        fsize = fpath.stat().st_size
        total_size += fsize
        for key in shard:
            weight_map[key] = fname
        print(f"  Wrote {fname} ({fsize / 1e9:.2f} GB, {len(shard)} tensors)")

    (dst / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Remove mlx-vlm's per-layer quantization block so mlx-serve/mlx-lm reads
    # BF16 dense projections as dense and detects NVFP4/MXFP8 experts by geometry.
    clean_cfg = dict(cfg)
    clean_cfg.pop("quantization", None)
    clean_cfg.pop("quantization_config", None)
    (dst / "config.json").write_text(
        json.dumps(clean_cfg, indent=2) + "\n", encoding="utf-8"
    )

    for name in ASSET_FILES:
        asset = src / name
        if asset.exists():
            place_asset(asset, dst / name, copy=copy_assets)

    if mtp_src is not None:
        place_asset(mtp_src, dst / "mtp.safetensors", copy=copy_assets)
        action = "Copied" if copy_assets else "Linked"
        print(f"  {action} mtp.safetensors (DSpark block drafter)")

    print(f"Done in {time.time() - t0:.2f}s -> {dst}")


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
        "--copy-assets",
        action="store_true",
        help="Copy tokenizer/template/MTP files instead of symlinking them.",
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
    return parser.parse_args(argv)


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
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
