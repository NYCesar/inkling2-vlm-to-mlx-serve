"""Comprehensive unit and integration tests for inkling2-vlm-to-mlx-serve."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mlx.core as mx

from inkling2_vlm_to_mlx_serve import cli

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_base_config(
    *,
    quantization: dict | None = None,
    quantization_config: dict | None = None,
    text_quantization_config: dict | None = None,
) -> dict:
    cfg: dict = {
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "vocab_size": 256,
        },
        "vision_config": {
            "hidden_size": 128,
            "projector_bias": False,
        },
    }
    if quantization is not None:
        cfg["quantization"] = quantization
    if quantization_config is not None:
        cfg["quantization_config"] = quantization_config
    if text_quantization_config is not None:
        cfg["text_config"]["quantization_config"] = text_quantization_config
    return cfg


def _make_dense_tensors(num_layers: int = 1) -> dict[str, mx.array]:
    tensors: dict[str, mx.array] = {
        "language_model.lm_head.weight": mx.zeros((64, 128), dtype=mx.bfloat16),
        "language_model.model.embed_tokens.weight": mx.zeros(
            (64, 128), dtype=mx.bfloat16
        ),
        "language_model.model.embed_norm.weight": mx.ones((128,), dtype=mx.bfloat16),
        "language_model.model.norm.weight": mx.ones((128,), dtype=mx.bfloat16),
        "language_model.model.final_input.query": mx.zeros((128,), dtype=mx.bfloat16),
        "language_model.model.message_queries": mx.zeros((1, 4, 128), dtype=mx.bfloat16),
    }
    for i in range(num_layers):
        p = f"language_model.model.layers.{i}."
        tensors[p + "input_layernorm.weight"] = mx.ones((128,), dtype=mx.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = mx.ones(
            (128,), dtype=mx.bfloat16
        )
        tensors[p + "self_attn.q_proj.weight"] = mx.zeros((128, 128), dtype=mx.bfloat16)
        tensors[p + "self_attn.o_proj.weight"] = mx.zeros((128, 128), dtype=mx.bfloat16)
        tensors[p + "attn_sconv.conv.weight"] = mx.zeros((128, 4, 1), dtype=mx.bfloat16)
        tensors[p + "mlp.gate_weight"] = mx.zeros((4, 128), dtype=mx.bfloat16)
        tensors[p + "mlp.e_score_correction_bias"] = mx.zeros((4,), dtype=mx.float32)
        tensors[p + "controllers.attn.down_weight"] = mx.zeros(
            (16, 256), dtype=mx.bfloat16
        )
        tensors[p + "controllers.attn.forget_weight"] = mx.zeros(
            (128, 16), dtype=mx.bfloat16
        )
        tensors[p + "controllers.attn.gain_weight"] = mx.zeros(
            (128, 16), dtype=mx.bfloat16
        )
    return tensors


def _add_nvfp4_experts(
    tensors: dict[str, mx.array],
    layer_idx: int,
    *,
    num_experts: int = 4,
    inter: int = 8,
    width: int = 16,
    scale_key: str = "weight_scale_2",
    scale_shape: tuple[int, ...] | None = None,
    scale_val: float = 0.5,
) -> None:
    p = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp."
    # NVFP4: bits=4, group_size=16 -> w_cols = width*4/32, s_cols = width/16
    w_cols = (width * 4) // 32
    s_cols = width // 16
    tensors[p + "gate_proj.weight"] = mx.ones(
        (num_experts, inter, w_cols), dtype=mx.uint32
    )
    tensors[p + "up_proj.weight"] = (
        mx.ones((num_experts, inter, w_cols), dtype=mx.uint32) * 2
    )
    tensors[p + "gate_proj.scales"] = mx.ones(
        (num_experts, inter, s_cols), dtype=mx.uint8
    )
    tensors[p + "up_proj.scales"] = (
        mx.ones((num_experts, inter, s_cols), dtype=mx.uint8) * 3
    )
    tensors[p + "down_proj.weight"] = mx.ones(
        (num_experts, width, w_cols), dtype=mx.uint32
    )
    tensors[p + "down_proj.scales"] = mx.ones(
        (num_experts, width, s_cols), dtype=mx.uint8
    )
    sh = (num_experts,) if scale_shape is None else scale_shape
    scale_arr = mx.full(sh, scale_val, dtype=mx.float32) if sh else mx.array(scale_val, dtype=mx.float32)
    tensors[p + f"gate_proj.{scale_key}"] = scale_arr
    tensors[p + f"up_proj.{scale_key}"] = scale_arr
    tensors[p + f"down_proj.{scale_key}"] = scale_arr


def _add_mxfp8_experts(
    tensors: dict[str, mx.array],
    layer_idx: int,
    *,
    num_experts: int = 4,
    inter: int = 8,
    width: int = 32,
) -> None:
    p = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp."
    # MXFP8: bits=8, group_size=32 -> w_cols = width*8/32, s_cols = width/32
    w_cols = (width * 8) // 32
    s_cols = width // 32
    tensors[p + "gate_proj.weight"] = mx.ones(
        (num_experts, inter, w_cols), dtype=mx.uint32
    )
    tensors[p + "up_proj.weight"] = (
        mx.ones((num_experts, inter, w_cols), dtype=mx.uint32) * 2
    )
    tensors[p + "gate_proj.scales"] = mx.ones(
        (num_experts, inter, s_cols), dtype=mx.uint8
    )
    tensors[p + "up_proj.scales"] = (
        mx.ones((num_experts, inter, s_cols), dtype=mx.uint8) * 3
    )
    tensors[p + "down_proj.weight"] = mx.ones(
        (num_experts, width, w_cols), dtype=mx.uint32
    )
    tensors[p + "down_proj.scales"] = mx.ones(
        (num_experts, width, s_cols), dtype=mx.uint8
    )


def _write_checkpoint(
    src_dir: Path,
    cfg: dict,
    tensors: dict[str, mx.array],
    *,
    sharded: bool = True,
    with_assets: bool = True,
) -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    mx.eval(*tensors.values())
    if sharded:
        fname = "model-00001-of-00001.safetensors"
        mx.save_safetensors(str(src_dir / fname), tensors)
        index = {
            "metadata": {"total_size": (src_dir / fname).stat().st_size},
            "weight_map": {k: fname for k in sorted(tensors)},
        }
        (src_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2), encoding="utf-8"
        )
    else:
        mx.save_safetensors(str(src_dir / "model.safetensors"), tensors)
    if with_assets:
        (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        (src_dir / "tiktoken").mkdir(exist_ok=True)
        (src_dir / "tiktoken" / "vocab.tiktoken").write_text("tok\n", encoding="utf-8")


class PathOverlapAndSafetyTests(unittest.TestCase):
    """Tests for #1 (path overlap guard), #7 (atomic staging), and #17 (special files/broken symlinks)."""

    def test_overlap_equal_parent_child_and_symlinks_preserve_src(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "models"
            src = parent / "model_a"
            sibling = parent / "model_b"
            sibling.mkdir(parents=True)
            (sibling / "keep.txt").write_text("precious", encoding="utf-8")

            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)
            (src / "mtp").mkdir()
            mx.save_safetensors(
                str(src / "mtp" / "model.safetensors"),
                {"layers.0.weight": mx.zeros((8, 8), dtype=mx.bfloat16)},
            )

            link_parent = root / "link_parent"
            os.symlink(parent, link_parent)
            link_to_src = root / "link_to_src"
            os.symlink(src, link_to_src)

            overlapping_cases = [
                (src, src),
                (src, link_parent / "model_a"),
                (link_to_src, src),
                (src, link_to_src),
                (src, parent),
                (src, src / "mtp"),
                (src, src / "nested" / "out"),
            ]
            for s, d in overlapping_cases:
                with self.subTest(src=s, dst=d):
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        cli.convert(s, d, overwrite=True)

            # Verify nothing in src, mtp, or sibling was deleted or altered.
            self.assertTrue((src / "config.json").is_file())
            self.assertTrue((src / "tokenizer.json").is_file())
            self.assertTrue((src / "mtp" / "model.safetensors").is_file())
            self.assertEqual((sibling / "keep.txt").read_text(), "precious")

    def test_overlap_with_sibling_mtp_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "my_model"
            sib_mtp = root / "my_model-mtp"
            sib_mtp.mkdir()
            mx.save_safetensors(
                str(sib_mtp / "model.safetensors"),
                {"layers.0.weight": mx.zeros((8, 8), dtype=mx.bfloat16)},
            )
            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            with self.assertRaisesRegex(ValueError, "overlap"):
                cli.convert(src, sib_mtp, overwrite=True)
            self.assertTrue((sib_mtp / "model.safetensors").is_file())

    def test_atomic_overwrite_preserves_prior_dst_on_mid_run_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            dst.mkdir()
            (dst / "prior_good_model.txt").write_text("valid-v1", encoding="utf-8")

            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            # 1. Fail on bad --shard-gb
            with self.assertRaises(ValueError):
                cli.convert(src, dst, shard_gb=float("nan"), overwrite=True)
            self.assertEqual((dst / "prior_good_model.txt").read_text(), "valid-v1")

            # 2. Fail mid-write during mx.save_safetensors
            with mock.patch.object(
                cli.mx, "save_safetensors", side_effect=RuntimeError("simulated disk full")
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated disk full"):
                    cli.convert(src, dst, overwrite=True)
            self.assertEqual((dst / "prior_good_model.txt").read_text(), "valid-v1")
            leftovers = [p.name for p in root.iterdir() if ".tmp-" in p.name or ".bak-" in p.name]
            self.assertEqual(leftovers, [])

            # 3. Fail during atomic swap (second rename fails) -> prior dst restored!
            real_rename = os.rename
            call_count = 0

            def flaky_rename(a, b):
                nonlocal call_count
                call_count += 1
                if call_count == 2:
                    raise OSError("simulated swap failure")
                return real_rename(a, b)

            with mock.patch.object(cli.os, "rename", side_effect=flaky_rename):
                with self.assertRaisesRegex(OSError, "simulated swap failure"):
                    cli.convert(src, dst, overwrite=True)
            self.assertEqual((dst / "prior_good_model.txt").read_text(), "valid-v1")
            leftovers = [p.name for p in root.iterdir() if ".tmp-" in p.name or ".bak-" in p.name]
            self.assertEqual(leftovers, [])

    def test_overwrite_symlink_dst_does_not_touch_target_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            unrelated = root / "unrelated_target"
            unrelated.mkdir()
            (unrelated / "keep.txt").write_text("do-not-delete", encoding="utf-8")
            dst_link = root / "dst_link"
            os.symlink(unrelated, dst_link)

            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            cli.convert(src, dst_link, overwrite=True)
            self.assertFalse(dst_link.is_symlink())
            self.assertTrue((dst_link / "config.json").is_file())
            self.assertEqual((unrelated / "keep.txt").read_text(), "do-not-delete")

    def test_special_file_fifo_dst_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            fifo = root / "dst_fifo"
            os.mkfifo(fifo)

            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            with self.assertRaisesRegex(ValueError, "special file"):
                cli.convert(src, fifo, overwrite=True)
            self.assertTrue(fifo.exists())

    def test_broken_symlinks_top_level_and_nested_rejected_early(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            dst.mkdir()
            (dst / "prior.txt").write_text("keep", encoding="utf-8")

            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            # Nested broken symlink inside tiktoken/
            os.symlink(root / "nonexistent_blob", src / "tiktoken" / "broken_link")
            with self.assertRaisesRegex(FileNotFoundError, "Broken symlink"):
                cli.convert(src, dst, copy_assets=True, overwrite=True)
            self.assertEqual((dst / "prior.txt").read_text(), "keep")

            # Remove nested, add top-level broken tokenizer.json symlink
            (src / "tiktoken" / "broken_link").unlink()
            (src / "tokenizer.json").unlink()
            os.symlink(root / "nonexistent_tok", src / "tokenizer.json")
            with self.assertRaisesRegex(FileNotFoundError, "Broken symlink"):
                cli.convert(src, dst, dry_run=True)

            # Fix tokenizer.json, add broken mtp/model.safetensors symlink
            (src / "tokenizer.json").unlink()
            (src / "tokenizer.json").write_text("{}", encoding="utf-8")
            (src / "mtp").mkdir()
            os.symlink(root / "nonexistent_mtp", src / "mtp" / "model.safetensors")
            with self.assertRaisesRegex(FileNotFoundError, "Broken symlink"):
                cli.convert(src, dst, dry_run=True)


class QuantizationConfigAndTensorTests(unittest.TestCase):
    """Tests for #2, #3, #5, #6, #8, #18."""

    def test_native_nvfp4_mxfp8_config_sanitization_and_streaming_eval(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"

            tensors = _make_dense_tensors(2)
            _add_nvfp4_experts(tensors, 0)
            _add_mxfp8_experts(tensors, 1)

            stale_quant = {
                "group_size": 16,
                "bits": 4,
                "mode": "nvfp4",
                "language_model.model.layers.0.mlp.switch_mlp.gate_proj": {
                    "group_size": 16,
                    "bits": 4,
                    "mode": "nvfp4",
                },
                "language_model.model.layers.1.mlp.switch_mlp.down_proj": {
                    "group_size": 32,
                    "bits": 8,
                    "mode": "mxfp8",
                },
            }
            cfg = _make_base_config(
                quantization=stale_quant,
                quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4"},
                text_quantization_config={"quant_method": "modelopt"},
            )
            _write_checkpoint(src, cfg, tensors)

            real_eval = mx.eval
            real_clear = mx.clear_cache
            eval_calls: list[int] = []
            clear_calls = 0

            def spy_eval(*args, **kwargs):
                eval_calls.append(len(args))
                return real_eval(*args, **kwargs)

            def spy_clear():
                nonlocal clear_calls
                clear_calls += 1
                return real_clear()

            buf = io.StringIO()
            with (
                mock.patch.object(cli.mx, "eval", side_effect=spy_eval),
                mock.patch.object(cli.mx, "clear_cache", side_effect=spy_clear),
                contextlib.redirect_stdout(buf),
            ):
                # Very small shard_gb forces multiple shards (~32 KiB per shard)
                cli.convert(src, dst, shard_gb=32 / (1024**2))

            out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            expected_q = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
            self.assertEqual(out_cfg["quantization"], expected_q)
            self.assertEqual(out_cfg["quantization_config"], expected_q)
            self.assertNotIn("quant_method", out_cfg["quantization_config"])
            self.assertNotIn("quantization_config", out_cfg["text_config"])
            self.assertNotIn("quantization", out_cfg["text_config"])
            self.assertNotIn("switch_mlp", json.dumps(out_cfg))

            # Verify streaming: multiple shards written, clear_cache called per shard,
            # and output prints GiB (not GB).
            index = json.loads(
                (dst / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
            shard_files = sorted(set(index["weight_map"].values()))
            self.assertGreater(len(shard_files), 1)
            self.assertEqual(clear_calls, len(shard_files))
            self.assertIn("GiB", buf.getvalue())
            self.assertNotIn(" GB,", buf.getvalue())
            # No single mx.eval call evaluated all output tensors at once
            self.assertTrue(all(n < len(index["weight_map"]) for n in eval_calls))

    def test_mxfp8_only_config_emits_mxfp8(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            tensors = _make_dense_tensors(1)
            _add_mxfp8_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            cli.convert(src, dst)
            out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                out_cfg["quantization"], {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            )
            self.assertEqual(out_cfg["quantization_config"], out_cfg["quantization"])

    def test_pure_bf16_checkpoint_omits_quantization_and_preserves_bf16_experts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            tensors = _make_dense_tensors(1)
            p = "language_model.model.layers.0.mlp.switch_mlp."
            gate = mx.arange(4 * 3 * 8, dtype=mx.bfloat16).reshape(4, 3, 8)
            up = (mx.arange(4 * 3 * 8, dtype=mx.bfloat16) + 100).reshape(4, 3, 8)
            down = mx.ones((4, 8, 3), dtype=mx.bfloat16)
            tensors[p + "gate_proj.weight"] = gate
            tensors[p + "up_proj.weight"] = up
            tensors[p + "down_proj.weight"] = down

            cfg = _make_base_config(
                quantization={"group_size": 16, "bits": 4, "mode": "nvfp4"},
                quantization_config={"quant_method": "modelopt"},
                text_quantization_config={"quant_method": "modelopt"},
            )
            _write_checkpoint(src, cfg, tensors)

            cli.convert(src, dst)
            out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("quantization", out_cfg)
            self.assertNotIn("quantization_config", out_cfg)
            self.assertNotIn("quantization_config", out_cfg["text_config"])

            loaded = mx.load(str(dst / "model-00001-of-00001.safetensors"))
            gu = loaded["model.language_model.layers.0.mlp.experts.gate_up_proj.weight"]
            self.assertEqual(gu.shape, (4, 6, 8))
            self.assertEqual(gu.dtype, mx.bfloat16)
            self.assertTrue(bool(mx.array_equal(gu[:, 0::2, :], gate).item()))
            self.assertTrue(bool(mx.array_equal(gu[:, 1::2, :], up).item()))

    def test_affine_quantized_dense_and_experts_plus_vision_merger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"

            tensors = _make_dense_tensors(1)
            # Quantize lm_head at 8-bit affine gs=64, others at 4-bit affine gs=64
            w_head = mx.random.normal((64, 128)).astype(mx.bfloat16)
            qw_h, sc_h, bi_h = mx.quantize(w_head, group_size=64, bits=8, mode="affine")
            tensors["language_model.lm_head.weight"] = qw_h
            tensors["language_model.lm_head.scales"] = sc_h
            tensors["language_model.lm_head.biases"] = bi_h

            for key in (
                "language_model.model.embed_tokens",
                "language_model.model.layers.0.self_attn.q_proj",
                "language_model.model.layers.0.self_attn.k_sconv.weight_proj",
                "vision_tower.proj_in",
                "vision_tower.proj_out",
            ):
                w = mx.random.normal((64, 128)).astype(mx.bfloat16)
                qw, sc, bi = mx.quantize(w, group_size=64, bits=4, mode="affine")
                tensors[f"{key}.weight"] = qw
                tensors[f"{key}.scales"] = sc
                tensors[f"{key}.biases"] = bi

            # Add projector biases (#5) + vision position embedding
            tensors["vision_tower.proj_in.bias"] = mx.zeros((64,), dtype=mx.bfloat16)
            tensors["vision_tower.proj_out.bias"] = mx.zeros((64,), dtype=mx.bfloat16)
            tensors["vision_tower.embeddings.position_embedding"] = mx.zeros(
                (16, 128), dtype=mx.bfloat16
            )

            # Affine-quantized experts (with .scales and .biases)
            p = "language_model.model.layers.0.mlp.switch_mlp."
            eg = mx.random.normal((4, 8, 128)).astype(mx.bfloat16)
            eu = mx.random.normal((4, 8, 128)).astype(mx.bfloat16)
            ed = mx.random.normal((4, 128, 128)).astype(mx.bfloat16)
            for name, arr in (("gate_proj", eg), ("up_proj", eu), ("down_proj", ed)):
                qw, sc, bi = mx.quantize(arr, group_size=64, bits=4, mode="affine")
                tensors[f"{p}{name}.weight"] = qw
                tensors[f"{p}{name}.scales"] = sc
                tensors[f"{p}{name}.biases"] = bi

            cfg = _make_base_config(
                quantization={
                    "group_size": 64,
                    "bits": 4,
                    "mode": "affine",
                    "language_model.lm_head": {
                        "group_size": 64,
                        "bits": 8,
                        "mode": "affine",
                    },
                    "language_model.model.layers.0.mlp.switch_mlp.gate_proj": {
                        "group_size": 64,
                        "bits": 4,
                        "mode": "affine",
                    },
                }
            )
            cfg["vision_config"]["projector_bias"] = True
            _write_checkpoint(src, cfg, tensors)

            cli.convert(src, dst)
            out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                out_cfg["quantization"],
                {
                    "group_size": 64,
                    "bits": 4,
                    "mode": "affine",
                    "lm_head": {"group_size": 64, "bits": 8, "mode": "affine"},
                },
            )
            self.assertEqual(out_cfg["quantization_config"], out_cfg["quantization"])

            loaded = mx.load(str(dst / "model-00001-of-00001.safetensors"))
            # Verify dense quantized keys
            self.assertIn("lm_head.scales", loaded)
            self.assertIn("lm_head.biases", loaded)
            self.assertIn("model.language_model.embed_tokens.scales", loaded)
            self.assertIn(
                "model.language_model.layers.0.self_attn.k_sconv.weight_proj.biases",
                loaded,
            )
            # Verify vision merger prefix match (#5)
            for sfx in ("weight", "bias", "scales", "biases"):
                self.assertIn(f"model.vision_tower.merger.linear_1.{sfx}", loaded)
                self.assertIn(f"model.vision_tower.merger.linear_2.{sfx}", loaded)
                self.assertNotIn(f"model.vision_tower.proj_in.{sfx}", loaded)
                self.assertNotIn(f"model.vision_tower.proj_out.{sfx}", loaded)
            self.assertIn(
                "model.vision_tower.embeddings.position_embedding.weight", loaded
            )
            # Verify affine experts interleaved biases
            eb = loaded["model.language_model.layers.0.mlp.experts.gate_up_proj.biases"]
            self.assertEqual(eb.shape[1], 16)
            self.assertIn("model.language_model.layers.0.mlp.experts.down_proj.biases", loaded)

    def test_nvfp4_outer_scale_shapes_and_weight_global_scale(self) -> None:
        # Test weight_scale_2 and weight_global_scale across (), (1,), (E, 1), (E,)
        for scale_key in ("weight_scale_2", "weight_global_scale"):
            for shape in ((), (1,), (4, 1), (4,)):
                with self.subTest(scale_key=scale_key, shape=shape):
                    with tempfile.TemporaryDirectory() as td:
                        root = Path(td)
                        src, dst = root / "src", root / "dst"
                        tensors = _make_dense_tensors(1)
                        _add_nvfp4_experts(
                            tensors,
                            0,
                            num_experts=4,
                            scale_key=scale_key,
                            scale_shape=shape,
                            scale_val=2.0,
                        )
                        _write_checkpoint(src, _make_base_config(), tensors)
                        cli.convert(src, dst)
                        loaded = mx.load(str(dst / "model-00001-of-00001.safetensors"))
                        gu_gs = loaded[
                            "model.language_model.layers.0.mlp.experts.gate_up_proj.global_scale"
                        ]
                        dn_gs = loaded[
                            "model.language_model.layers.0.mlp.experts.down_proj.global_scale"
                        ]
                        self.assertEqual(gu_gs.shape, (4,))
                        self.assertEqual(dn_gs.shape, (4,))
                        self.assertEqual(gu_gs.dtype, mx.float32)
                        expected = (
                            cli.NVFP4_GLOBAL_UNIT / 2.0
                            if scale_key == "weight_global_scale"
                            else cli.NVFP4_GLOBAL_UNIT * 2.0
                        )
                        self.assertTrue(
                            bool(mx.allclose(gu_gs, mx.full((4,), expected)).item())
                        )

    def test_nvfp4_outer_scale_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Mismatched scalar () vs 1-D (4,) differing values must fail (not silently emit ())
            src = root / "mismatch"
            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0, num_experts=4)
            p = "language_model.model.layers.0.mlp.switch_mlp."
            tensors[p + "gate_proj.weight_scale_2"] = mx.array(1.0, dtype=mx.float32)
            tensors[p + "up_proj.weight_scale_2"] = mx.array(
                [1.0, 2.0, 1.0, 1.0], dtype=mx.float32
            )
            _write_checkpoint(src, _make_base_config(), tensors)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                cli.convert(src, root / "out1", dry_run=True)

            # 2. Zero in weight_global_scale must fail
            src2 = root / "zero_wgs"
            tensors2 = _make_dense_tensors(1)
            _add_nvfp4_experts(
                tensors2, 0, num_experts=4, scale_key="weight_global_scale", scale_val=0.0
            )
            _write_checkpoint(src2, _make_base_config(), tensors2)
            with self.assertRaisesRegex(ValueError, "zero"):
                cli.convert(src2, root / "out2", dry_run=True)

            # 3. Non-finite weight_scale_2 must fail
            src3 = root / "nan_ws2"
            tensors3 = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors3, 0, num_experts=4, scale_val=float("nan"))
            _write_checkpoint(src3, _make_base_config(), tensors3)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                cli.convert(src3, root / "out3", dry_run=True)

            # 4. Both weight_scale_2 and weight_global_scale on same projection
            src4 = root / "both_scales"
            tensors4 = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors4, 0, num_experts=4)
            tensors4[p + "down_proj.weight_global_scale"] = mx.ones((4,), dtype=mx.float32)
            _write_checkpoint(src4, _make_base_config(), tensors4)
            with self.assertRaisesRegex(ValueError, "both"):
                cli.convert(src4, root / "out4", dry_run=True)

            # 5. Invalid shape (2, 2) for E=4
            src5 = root / "bad_shape"
            tensors5 = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors5, 0, num_experts=4, scale_shape=(2, 2))
            _write_checkpoint(src5, _make_base_config(), tensors5)
            with self.assertRaisesRegex(ValueError, "invalid shape"):
                cli.convert(src5, root / "out5", dry_run=True)

    def test_down_proj_only_nvfp4_counter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            tensors = _make_dense_tensors(1)
            _add_mxfp8_experts(tensors, 0, num_experts=4)
            # Add down_proj NVFP4 outer scale only (and adjust down_proj to NVFP4 shape)
            p = "language_model.model.layers.0.mlp.switch_mlp."
            tensors[p + "down_proj.weight"] = mx.ones((4, 16, 2), dtype=mx.uint32)
            tensors[p + "down_proj.scales"] = mx.ones((4, 16, 1), dtype=mx.uint8)
            tensors[p + "down_proj.weight_scale_2"] = mx.ones((4,), dtype=mx.float32)
            _write_checkpoint(src, _make_base_config(), tensors)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.convert(src, root / "dst", dry_run=True)
            out = buf.getvalue()
            self.assertIn("1 NVFP4", out)
            self.assertNotIn("MXFP8/MXFP4", out)


class DrafterMtpAndDFlash2Tests(unittest.TestCase):
    """Tests for #4 (quantized MTP dequantization), #15 (sibling -mtp & --mtp), and #16 (drafter/)."""

    def test_quantized_mtp_is_dequantized_to_bf16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            mtp_dir = src / "mtp"
            mtp_dir.mkdir()
            (mtp_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "inkling2_dspark",
                        "quantization": {
                            "group_size": 64,
                            "bits": 4,
                            "mode": "affine",
                        },
                    }
                ),
                encoding="utf-8",
            )
            orig_w = mx.random.normal((64, 128)).astype(mx.bfloat16)
            qw, sc, bi = mx.quantize(orig_w, group_size=64, bits=4, mode="affine")
            markov = mx.random.normal((32, 32)).astype(mx.float32)
            mx.save_safetensors(
                str(mtp_dir / "model.safetensors"),
                {
                    "layers.0.self_attn.q_proj.weight": qw,
                    "layers.0.self_attn.q_proj.scales": sc,
                    "layers.0.self_attn.q_proj.biases": bi,
                    "markov_head.proj.weight": markov,
                },
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.convert(src, dst)
            self.assertIn("Dequantized 1 quantized MTP layer(s) to BF16", buf.getvalue())

            out_mtp = dst / "mtp.safetensors"
            self.assertTrue(out_mtp.is_file())
            self.assertFalse(out_mtp.is_symlink())
            loaded = mx.load(str(out_mtp))
            self.assertEqual(
                set(loaded.keys()),
                {"layers.0.self_attn.q_proj.weight", "markov_head.proj.weight"},
            )
            dq_w = loaded["layers.0.self_attn.q_proj.weight"]
            self.assertEqual(dq_w.dtype, mx.bfloat16)
            self.assertEqual(dq_w.shape, (64, 128))
            # Verify mlx-serve's draft.zig affine 8-bit quantization now succeeds!
            q8 = mx.quantize(dq_w, group_size=64, bits=8, mode="affine")
            mx.eval(*q8)
            self.assertEqual(loaded["markov_head.proj.weight"].dtype, mx.float32)

    def test_sibling_mtp_discovery_and_explicit_mtp_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "my_ckpt"
            sib_mtp = root / "my_ckpt-mtp"
            custom_mtp = root / "custom_mtp"
            sib_mtp.mkdir()
            custom_mtp.mkdir()

            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            mx.save_safetensors(
                str(sib_mtp / "model.safetensors"),
                {"sibling_marker.weight": mx.ones((8, 8), dtype=mx.bfloat16)},
            )
            mx.save_safetensors(
                str(custom_mtp / "model.safetensors"),
                {"custom_marker.weight": mx.ones((8, 8), dtype=mx.bfloat16)},
            )

            # Auto-discover sibling <src>-mtp/model.safetensors
            dst1 = root / "dst1"
            cli.convert(src, dst1)
            self.assertIn(
                "sibling_marker.weight", mx.load(str(dst1 / "mtp.safetensors"))
            )

            # Explicit --mtp directory overrides sibling
            dst2 = root / "dst2"
            cli.convert(src, dst2, mtp=custom_mtp)
            self.assertIn(
                "custom_marker.weight", mx.load(str(dst2 / "mtp.safetensors"))
            )

            # Explicit --mtp file path
            dst3 = root / "dst3"
            cli.convert(src, dst3, mtp=custom_mtp / "model.safetensors")
            self.assertIn(
                "custom_marker.weight", mx.load(str(dst3 / "mtp.safetensors"))
            )

    def test_dflash2_drafter_dir_preserved_dense_and_quantized(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            _write_checkpoint(src, _make_base_config(), tensors)

            drafter = src / "drafter"
            drafter.mkdir()
            (drafter / "config.json").write_text(
                json.dumps({"model_type": "dflash2", "num_hidden_layers": 2}),
                encoding="utf-8",
            )
            mx.save_safetensors(
                str(drafter / "model.safetensors"),
                {"fc.weight": mx.zeros((64, 128), dtype=mx.bfloat16)},
            )

            # Dense drafter symlinked / copied
            dst1 = root / "dst1"
            cli.convert(src, dst1)
            self.assertTrue((dst1 / "drafter").is_symlink())
            self.assertTrue((dst1 / "drafter" / "config.json").is_file())

            dst2 = root / "dst2"
            cli.convert(src, dst2, copy_assets=True)
            self.assertFalse((dst2 / "drafter").is_symlink())
            self.assertTrue((dst2 / "drafter" / "model.safetensors").is_file())

            # Quantized drafter automatically dequantized to BF16
            qw, sc, bi = mx.quantize(
                mx.random.normal((64, 128)).astype(mx.bfloat16),
                group_size=64,
                bits=4,
                mode="affine",
            )
            (drafter / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "dflash2",
                        "quantization": {
                            "group_size": 64,
                            "bits": 4,
                            "mode": "affine",
                        },
                    }
                ),
                encoding="utf-8",
            )
            mx.save_safetensors(
                str(drafter / "model.safetensors"),
                {"fc.weight": qw, "fc.scales": sc, "fc.biases": bi},
            )
            dst3 = root / "dst3"
            cli.convert(src, dst3)
            self.assertFalse((dst3 / "drafter").is_symlink())
            loaded = mx.load(str(dst3 / "drafter" / "model.safetensors"))
            self.assertEqual(set(loaded.keys()), {"fc.weight"})
            self.assertEqual(loaded["fc.weight"].dtype, mx.bfloat16)
            dcfg = json.loads((dst3 / "drafter" / "config.json").read_text())
            self.assertNotIn("quantization", dcfg)


class InputValidationTests(unittest.TestCase):
    """Tests for #11 (--shard-gb), #12 (config/index), and #13 (malformed keys/ndim)."""

    def test_shard_gb_validation(self) -> None:
        for bad in (0, 0.0, -5.0, float("nan"), float("inf"), float("-inf"), 1e308, 1e-12):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cli.validate_shard_gb(bad)

        # CLI rejects bad --shard-gb even under --dry-run
        for bad_str in ("0", "-5", "nan", "inf", "1e308"):
            with self.subTest(cli_bad=bad_str):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        cli.parse_args(
                            ["--src", "a", "--dst", "b", "--shard-gb", bad_str, "--dry-run"]
                        )
                    self.assertNotEqual(ctx.exception.code, 0)

    def test_config_and_index_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. List config.json -> ValueError (not AttributeError)
            s1 = root / "s1"
            s1.mkdir()
            (s1 / "config.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Expected JSON object"):
                cli.convert(s1, root / "d1", dry_run=True)

            # 2. Invalid JSON includes filename
            s2 = root / "s2"
            s2.mkdir()
            (s2 / "config.json").write_text("{bad json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "config.json"):
                cli.convert(s2, root / "d2", dry_run=True)

            # 3. Missing weight_map -> ValueError (not bare KeyError)
            s3 = root / "s3"
            s3.mkdir()
            (s3 / "config.json").write_text(
                json.dumps(_make_base_config()), encoding="utf-8"
            )
            (s3 / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "weight_map"):
                cli.convert(s3, root / "d3", dry_run=True)

            # 4. Empty weight_map: {} -> ValueError
            (s3 / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "non-empty"):
                cli.convert(s3, root / "d3", dry_run=True)

            # 5. Path traversal ../outside.safetensors -> ValueError
            outside = root / "outside.safetensors"
            mx.save_safetensors(
                str(outside), {"language_model.lm_head.weight": mx.zeros((4, 4))}
            )
            (s3 / "model.safetensors.index.json").write_text(
                json.dumps(
                    {"weight_map": {"language_model.lm_head.weight": "../outside.safetensors"}}
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "escapes"):
                cli.convert(s3, root / "d3", dry_run=True)

            # 6. Cross-shard duplicate tensor key -> ValueError
            s4 = root / "s4"
            s4.mkdir()
            (s4 / "config.json").write_text(
                json.dumps(_make_base_config()), encoding="utf-8"
            )
            mx.save_safetensors(
                str(s4 / "shard1.safetensors"),
                {"language_model.lm_head.weight": mx.zeros((4, 4), dtype=mx.bfloat16)},
            )
            mx.save_safetensors(
                str(s4 / "shard2.safetensors"),
                {"language_model.lm_head.weight": mx.ones((4, 4), dtype=mx.bfloat16)},
            )
            (s4 / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "language_model.lm_head.weight": "shard1.safetensors",
                            "dummy": "shard2.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate source tensor key"):
                cli.convert(s4, root / "d4", dry_run=True)

            # 7. Valid HF-cache-style leaf symlink shard (extensionless blob) -> succeeds!
            blobs = root / "blobs"
            blobs.mkdir()
            s5 = root / "snapshots" / "rev1"
            s5.mkdir(parents=True)
            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            tmp_sf = blobs / "abc123.safetensors"
            mx.save_safetensors(str(tmp_sf), tensors)
            blob_file = blobs / "abc123"
            tmp_sf.rename(blob_file)
            os.symlink(
                Path("..") / ".." / "blobs" / "abc123",
                s5 / "model-00001-of-00001.safetensors",
            )
            (s5 / "config.json").write_text(
                json.dumps(_make_base_config()), encoding="utf-8"
            )
            (s5 / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            k: "model-00001-of-00001.safetensors" for k in tensors
                        }
                    }
                ),
                encoding="utf-8",
            )
            cli.convert(s5, root / "d5", dry_run=True)

    def test_malformed_keys_and_ndim_raise_contextual_value_errors(self) -> None:
        bad_keys = [
            "language_model.model.layers.0",
            "language_model.model.layers.0.controllers.attn",
            "language_model.model.layers.0.controllers.unknown.down_weight",
            "language_model.model.layers.0.controllers.attn.down_weight.scales",
            "language_model.model.layers.foo.mlp.switch_mlp.gate_proj.weight",
            "language_model.model.layers.foo.input_layernorm.weight",
            "language_model.model.layers.00.mlp.switch_mlp.gate_proj.weight",
            "language_model.model.layers.00.input_layernorm.weight",
            "vision_tower.layers.foo.mlp.fc1.weight",
            "vision_tower.proj_in",
        ]
        for k in bad_keys:
            with self.subTest(key=k):
                with self.assertRaises(ValueError):
                    cli.map_key(k)

        # interleave_gate_up with 1-D tensor raises ValueError (not IndexError)
        with self.assertRaisesRegex(ValueError, "at least 2 dimensions"):
            cli.interleave_gate_up(mx.zeros((4,)), mx.zeros((4,)), context="test")

        # Asymmetric expert weight_scale_2 raises contextual ValueError (not KeyError)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            tensors = _make_dense_tensors(1)
            _add_nvfp4_experts(tensors, 0)
            del tensors["language_model.model.layers.0.mlp.switch_mlp.up_proj.weight_scale_2"]
            _write_checkpoint(src, _make_base_config(), tensors)
            with self.assertRaisesRegex(ValueError, "asymmetric"):
                cli.convert(src, root / "dst", dry_run=True)


class PackagingAndCompatibilityTests(unittest.TestCase):
    """Tests for #9, #10, #14 (package layout, convert.py wrapper, Python 3.10 AST)."""

    def test_python_310_ast_compatibility(self) -> None:
        py_files = [
            REPO_ROOT / "convert.py",
            REPO_ROOT / "inkling2_vlm_to_mlx_serve" / "__init__.py",
            REPO_ROOT / "inkling2_vlm_to_mlx_serve" / "cli.py",
            REPO_ROOT / "tests" / "test_convert.py",
        ]
        for path in py_files:
            with self.subTest(path=path.name):
                ast.parse(
                    path.read_text(encoding="utf-8"),
                    filename=str(path),
                    feature_version=(3, 10),
                )

    def test_root_convert_py_wrapper_cli(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "convert.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--mtp", proc.stdout)
        self.assertIn("--shard-gb", proc.stdout)
        self.assertIn("--overwrite", proc.stdout)

    def test_real_mlx_vlm_quantized_model_roundtrip_if_available(self) -> None:
        try:
            from mlx.utils import tree_flatten
            from mlx_vlm.models.inkling2 import (
                Model,
                ModelConfig,
                TextConfig,
                VisionConfig,
            )
            from mlx_vlm.quant_utils import quantize_model
        except ImportError:
            self.skipTest("mlx_vlm not installed in test interpreter")

        tc = TextConfig(
            hidden_size=128,
            num_hidden_layers=3,
            vocab_size=256,
            unpadded_vocab_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            d_rel=16,
            rel_extent=16,
            swa_head_dim=32,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            sliding_window_size=16,
            local_layer_ids=[0, 2],
            sconv_kernel_size=4,
            n_layers_per_attn_res_block=1,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=0,
            intermediate_size=64,
            loop_config={
                "core_start": 1,
                "core_end": 2,
                "num_passes": 2,
                "gate_rank": 16,
            },
        )
        vc = VisionConfig(
            hidden_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            text_hidden_size=128,
            projection_hidden_dim=128,
            projector_bias=True,
            adapter_merge_size=2,
            native_patch_size=4,
            posemb_grid_size=4,
            num_channels=3,
        )
        mc = ModelConfig(text_config=tc, vision_config=vc, model_type="inkling2_loop")
        model = Model(mc)
        model_q, qcfg = quantize_model(
            model,
            {"model_type": "inkling2_loop"},
            group_size=64,
            bits=4,
            mode="affine",
        )
        weights = dict(tree_flatten(model_q.parameters()))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, dst = root / "src", root / "dst"
            _write_checkpoint(src, qcfg, weights, sharded=False, with_assets=False)
            cli.convert(src, dst)
            out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                out_cfg["quantization"],
                {"group_size": 64, "bits": 4, "mode": "affine"},
            )
            loaded = mx.load(str(dst / "model-00001-of-00001.safetensors"))
            self.assertIn("model.vision_tower.merger.linear_1.bias", loaded)
            self.assertIn("model.vision_tower.merger.linear_2.scales", loaded)
            self.assertIn("model.language_model.layers.1.mlp.experts.gate_up_proj.biases", loaded)


if __name__ == "__main__":
    unittest.main()
