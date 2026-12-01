# inkling2-vlm-to-mlx-serve

Losslessly repack any `mlx-vlm` **Inkling 2 Mini** (`inkling2_loop`) checkpoint into the native **`mlx-lm` / [`mlx-serve`](https://github.com/ddalcu/mlx-serve)** layout—in seconds, with **zero re-quantization** and **zero re-download**.

## Why this exists

`mlx-serve` (`v26.11.4+`) supports three Inkling 2 Mini checkpoint layouts:
- `model.language_model.*` (`mlx-lm` pack)
- `model.llm.*` (Thinking Machines release layout)
- `model.*` (oMLX oQ pack)

Checkpoints created with `mlx_vlm convert --mtp` store tensors under `language_model.model.*` with split `switch_mlp.{gate_proj,up_proj}` banks, `weight_scale_2` NVFP4 outer scales, and `mtp/model.safetensors`, which causes `mlx-serve` to refuse the load with `Inkling2PackLayoutUnknown`.

This tool remaps those tensors **losslessly** into `mlx-serve`'s native `mlx-lm` layout so you can run your existing local checkpoint on `mlx-serve` with M5 NAX kernels, bundled DSpark MTP block drafting, vision support, and prefix caching—without modifying `mlx-serve` or re-downloading ~20 GB of weights.

## Quickstart

Requires Python 3.10+ and `mlx` (`>= 0.32.5`) on Apple Silicon:

```bash
# 1. Validate a local mlx-vlm Inkling 2 Mini checkpoint without writing files
python3 convert.py \
  --src ~/.cache/huggingface/hub/models--<org>--<model>/snapshots/<rev> \
  --dst ~/.mlx-serve/models/<org>/<model> \
  --dry-run

# 2. Repack losslessly (~4–6s on Apple Silicon SSD)
python3 convert.py \
  --src ~/.cache/huggingface/hub/models--<org>--<model>/snapshots/<rev> \
  --dst ~/.mlx-serve/models/<org>/<model>

# 3. Serve with mlx-serve
mlx-serve --serve --model-dir ~/.mlx-serve/models --max-concurrent 4 --metrics
```

Pass `--copy-assets` if you plan to move `--dst` to another machine or remove `--src` later (by default, tokenizer files, chat template, and `mtp.safetensors` are symlinked).

## What gets remapped

| Component | `mlx-vlm` source | `mlx-lm` / `mlx-serve` target | Transform |
|---|---|---|---|
| LM head | `language_model.lm_head.weight` | `lm_head.weight` | Rename |
| Embeddings & norms | `language_model.model.*` | `model.language_model.*` | Rename |
| Loop message queries | `language_model.model.message_queries` | `model.language_model.message_input.query` | Rename |
| Loop message gates | `controllers.{attn,k,v,mlp}.{down,forget,gain}_weight` | `{q,k,v,mlp}_message_gate.{down_proj,forget_gate_proj,message_gate_proj}.weight` | Rename |
| Short convolutions | `{attn,mlp}_sconv.conv.weight`, `self_attn.{k,v}_sconv.conv.weight` | `post_{attention,mlp}_convolution.conv1d.weight`, `self_attn.{k,v}_sconv.conv1d.weight` | Rename |
| Attention scales / rel | `self_attn.{q_scale,rel_scale,rel_proj}` | `self_attn.{q_l2_clip.scale,rel_l2_clip.scale,rel_logits_proj.proj}` | Rename |
| Router | `mlp.gate_weight`, `mlp.e_score_correction_bias` | `mlp.gate.weight`, `mlp.gate.e_score_correction_bias` | Rename |
| MoE gate+up experts | `mlp.switch_mlp.{gate_proj,up_proj}.{weight,scales}` | `mlp.experts.gate_up_proj.{weight,scales}` | Interleave alternating `[gate, up]` rows (exact inverse of `_split_gate_up`) |
| MoE NVFP4 outer scales (layers 0–19) | `mlp.switch_mlp.*.weight_scale_2` | `mlp.experts.*.global_scale` | `weight_scale_2 * 2688.0` (`6 * 448`); asserts `gate_proj == up_proj` |
| MoE MXFP8 experts (layers 20–23) | `mlp.switch_mlp.down_proj.{weight,scales}` | `mlp.experts.down_proj.{weight,scales}` | Geometry-detected MXFP8 preserved as-is |
| Vision tower | `vision_tower.*` (`position_embedding`, `proj_in`, `proj_out`) | `model.vision_tower.*` (`position_embedding.weight`, `merger.linear_1`, `merger.linear_2`) | Rename |
| DSpark MTP drafter | `mtp/model.safetensors` | `mtp.safetensors` | Symlink (or copy with `--copy-assets`) |
| `config.json` | Contains `mlx-vlm` per-layer `quantization` map | Strips `quantization` / `quantization_config` | Preserves BF16 dense projections + geometry-detected NVFP4/MXFP8 experts |

## Measured impact

Tested on an **Apple M5 Ultra (96 GB)** with an NVFP4/MXFP8/BF16 Inkling 2 Mini checkpoint (`~19.5 GB`):

- **Repack time:** `3.6 s` (all 1,271 source tensors validated; `0.0` max diff on `gate_proj`/`up_proj` NVFP4 outer scales)
- **Parity:** Exact greedy top-1 agreement (`temp=0`) and valid tool-call extraction vs. `mlx_vlm.server`
- **Decode speed:** `34–48 tok/s` (`mlx_vlm.server`, serial) → **`87.8–105.0 tok/s`** (`mlx-serve v26.11.4` with native DSpark `block=8` drafting + M5 NAX)

## Acknowledgements

Built for use with [Thinking Machines' Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [`mlx-vlm`](https://github.com/Blaizzy/mlx-vlm), [`mlx-lm`](https://github.com/ml-explore/mlx-lm), and [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve).

## License

MIT
