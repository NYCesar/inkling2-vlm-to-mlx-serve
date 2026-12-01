# inkling2-vlm-to-mlx-serve

Losslessly repack `mlx-vlm` **Inkling 2 Mini** (`inkling2_loop`) checkpoints into the native **`mlx-lm` (PR #2086+) / [`mlx-serve`](https://github.com/ddalcu/mlx-serve)** layout—in seconds, with **zero re-quantization** of trunk weights and **zero re-download**.

Supports native mixed NVFP4/MXFP8 + BF16 checkpoints, affine-quantized checkpoints (`mlx_vlm.convert -q`), and unquantized BF16 checkpoints (`mlx_vlm.convert -d`), along with vision towers (`projector_bias` and quantized mergers), DSpark MTP draft heads, and DFlash2 `drafter/` directories.

## Why this exists

`mlx-serve` (`v26.11.4+`) supports three Inkling 2 Mini checkpoint layouts:
- `model.language_model.*` (`mlx-lm` pack)
- `model.llm.*` (Thinking Machines release layout)
- `model.*` (oMLX oQ pack)

Checkpoints created with `mlx_vlm.convert --mtp` store tensors under `language_model.model.*` with split `switch_mlp.{gate_proj,up_proj}` banks, `weight_scale_2` / `weight_global_scale` NVFP4 outer scales, and MTP weights in `<mlx-path>-mtp/model.safetensors` (or `<mlx-path>/mtp/model.safetensors` when `--mtp-output <mlx-path>/mtp` is passed), which causes `mlx-serve` to refuse the load with `Inkling2PackLayoutUnknown`.

This tool remaps those tensors **losslessly** into the native `mlx-lm` layout so you can run your existing local checkpoint on `mlx-serve` (with M5 NAX kernels, DSpark/DFlash2 drafting, vision support, and prefix caching) or `mlx-lm` (PR #2086+)—without modifying `mlx-serve` or re-downloading ~20 GB of weights.

## Installation

Requires Python 3.10+ and `mlx` (`>= 0.32.5`) on Apple Silicon.

Install as a CLI tool (exposes `inkling2-vlm-to-mlx-serve`):

```bash
# With uv
uv tool install .
# or run inside a project checkout
uv sync && uv run inkling2-vlm-to-mlx-serve --help

# Or with pip
pip install .
```

You can also run the repo-root script directly without installing (using an environment that already has `mlx`):

```bash
python3 convert.py --help
```

## Quickstart

```bash
# 1. Validate a local mlx-vlm Inkling 2 Mini checkpoint without writing files
inkling2-vlm-to-mlx-serve \
  --src ~/.cache/huggingface/hub/models--<org>--<model>/snapshots/<rev> \
  --dst ~/.mlx-serve/models/<org>/<model> \
  --dry-run

# 2. Repack losslessly (~4–6s on Apple Silicon SSD)
inkling2-vlm-to-mlx-serve \
  --src ~/.cache/huggingface/hub/models--<org>--<model>/snapshots/<rev> \
  --dst ~/.mlx-serve/models/<org>/<model>

# 3. Serve with mlx-serve
mlx-serve --serve --model-dir ~/.mlx-serve/models --max-concurrent 4 --metrics
```

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--src PATH` | *(required)* | Source `mlx-vlm` Inkling 2 Mini (`inkling2_loop`) checkpoint directory. |
| `--dst PATH` | *(required)* | Output directory (e.g. `~/.mlx-serve/models/<org>/<model>`). Must not overlap `--src` or the MTP source. |
| `--shard-gb FLOAT` | `4.5` | Target maximum safetensors shard size in GiB (`> 0`, finite, `<= 1024`). Evaluated and saved one shard at a time to keep peak RAM low. |
| `--mtp PATH` | auto | Explicit path to MTP draft weights (a `.safetensors` file or directory containing `model.safetensors`). Overrides auto-discovery of `<src>/mtp/model.safetensors`, `<src>/mtp.safetensors`, and sibling `<src>-mtp/model.safetensors`. |
| `--copy-assets` | off | Copy tokenizer, template, dense MTP, and DFlash2 `drafter/` files instead of symlinking them (recommended if you plan to move `--dst` or remove `--src`). |
| `--dry-run` | off | Validate arguments, `config.json`, shard index, assets, drafter weights, and tensor layout/scales without writing any files. |
| `--overwrite` | off | Atomically replace an existing `--dst` via a sibling temporary staging directory (preserves the previous `--dst` intact if any error occurs). |

## What gets remapped

| Component | `mlx-vlm` source | `mlx-lm` / `mlx-serve` target | Transform |
|---|---|---|---|
| LM head | `language_model.lm_head.{weight,bias,scales,biases}` | `lm_head.{weight,bias,scales,biases}` | Rename |
| Embeddings & norms | `language_model.model.embed_tokens.{weight,scales,biases}`, `embed_norm.weight`, `norm.weight`, `final_input.query` | `model.language_model.*` | Rename |
| Dense attention & sconv linear projections | `self_attn.{q,k,v,o,r,gate,sink}_proj.{weight,bias,scales,biases}`, `self_attn.{k,v}_sconv.weight_proj.{weight,bias,scales,biases}` | `model.language_model.layers.<L>.*` | Rename (BF16 or quantized) |
| Loop message queries | `language_model.model.message_queries` | `model.language_model.message_input.query` | Rename |
| Loop message gates | `controllers.{attn,k,v,mlp}.{down,forget,gain}_weight` | `{q,k,v,mlp}_message_gate.{down_proj,forget_gate_proj,message_gate_proj}.weight` | Rename |
| Short convolutions | `{attn,mlp}_sconv.conv.weight`, `self_attn.{k,v}_sconv.conv.weight` | `post_{attention,mlp}_convolution.conv1d.weight`, `self_attn.{k,v}_sconv.conv1d.weight` | Rename |
| Attention scales / rel | `self_attn.{q_scale,rel_scale,rel_proj}` | `self_attn.{q_l2_clip.scale,rel_l2_clip.scale,rel_logits_proj.proj}` | Rename |
| Router | `mlp.gate_weight`, `mlp.e_score_correction_bias` | `mlp.gate.weight`, `mlp.gate.e_score_correction_bias` | Rename |
| MoE gate+up experts | `mlp.switch_mlp.{gate_proj,up_proj}.{weight,scales,biases}` | `mlp.experts.gate_up_proj.{weight,scales,biases}` | Interleave alternating `[gate, up]` rows (exact inverse of `_split_gate_up`); `.scales`/`.biases` optional (supports NVFP4, MXFP8/MXFP4, affine, and BF16) |
| MoE down experts | `mlp.switch_mlp.down_proj.{weight,scales,biases}` | `mlp.experts.down_proj.{weight,scales,biases}` | Rename (all layers; `.scales`/`.biases` optional for NVFP4, MXFP8/MXFP4, affine, and BF16) |
| MoE NVFP4 outer scales | `mlp.switch_mlp.*.{weight_scale_2,weight_global_scale}` | `mlp.experts.*.global_scale` | `weight_scale_2 * 2688.0` or `2688.0 / weight_global_scale` (`6 * 448`), broadcast to 1-D `(E,)` `float32`; asserts `gate_proj == up_proj` |
| Vision tower | `vision_tower.embeddings.position_embedding`, `vision_tower.proj_in.*`, `vision_tower.proj_out.*`, `vision_tower.*` | `model.vision_tower.embeddings.position_embedding.weight`, `model.vision_tower.merger.linear_1.*`, `model.vision_tower.merger.linear_2.*`, `model.vision_tower.*` | Prefix rename (preserves `.weight`, `.bias`, `.scales`, `.biases`) |
| DSpark MTP drafter | `mtp/model.safetensors`, `mtp.safetensors`, `<src>-mtp/model.safetensors`, or `--mtp PATH` | `mtp.safetensors` | Symlink/copy if dense float; automatically dequantized to BF16 if quantized (`mlx_vlm.convert -q --mtp`) |
| DFlash2 drafter | `drafter/` (`config.json`, `model.safetensors`) | `drafter/` | Preserved via symlink/copy (auto-dequantized to BF16 if quantized) |
| `config.json` | `mlx-vlm` per-layer `quantization` (with `switch_mlp` paths) & nested `text_config.quantization_config` | Clean top-level MLX `quantization` + `quantization_config` (or omitted for pure BF16) | Drops stale `switch_mlp` paths and nested `text_config.quantization_config`; compatible with both `mlx-serve` and `mlx-lm` (PR #2086+) |

## Measured impact

Tested on an **Apple M5 Ultra (96 GB)** with an NVFP4/MXFP8/BF16 Inkling 2 Mini checkpoint (`~19.5 GB`):

- **Repack time:** `3.6 s` (all 1,271 source tensors validated; `0.0` max diff on `gate_proj`/`up_proj` NVFP4 outer scales)
- **Parity:** Exact greedy top-1 agreement (`temp=0`) and valid tool-call extraction vs. `mlx_vlm.server`
- **Decode speed:** `34–48 tok/s` (`mlx_vlm.server`, serial) → **`87.8–105.0 tok/s`** (`mlx-serve v26.11.4` with native DSpark `block=8` drafting + M5 NAX)

## Acknowledgements

Built for use with [Thinking Machines' Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [`mlx-vlm`](https://github.com/Blaizzy/mlx-vlm), [`mlx-lm`](https://github.com/ml-explore/mlx-lm), and [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve).

## License

MIT
