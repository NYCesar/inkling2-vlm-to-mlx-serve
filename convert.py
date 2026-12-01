#!/usr/bin/env python3
"""Backwards-compatible CLI entry point wrapper for inkling2_vlm_to_mlx_serve."""

from __future__ import annotations

from inkling2_vlm_to_mlx_serve.cli import (
    ASSET_FILES,
    CTL_LEAF_MAP,
    CTL_MAP,
    DIRECT_LAYER_RENAMES,
    NVFP4_GLOBAL_UNIT,
    PASSTHROUGH_LAYER_KEYS,
    convert,
    dequantize_drafter_weights,
    find_drafter_dir,
    find_mtp_weights,
    find_source_shards,
    interleave_gate_up,
    main,
    map_key,
    parse_args,
    place_asset,
    validate_no_path_overlap,
    validate_shard_gb,
)

__all__ = [
    "ASSET_FILES",
    "CTL_LEAF_MAP",
    "CTL_MAP",
    "DIRECT_LAYER_RENAMES",
    "NVFP4_GLOBAL_UNIT",
    "PASSTHROUGH_LAYER_KEYS",
    "convert",
    "dequantize_drafter_weights",
    "find_drafter_dir",
    "find_mtp_weights",
    "find_source_shards",
    "interleave_gate_up",
    "main",
    "map_key",
    "parse_args",
    "place_asset",
    "validate_no_path_overlap",
    "validate_shard_gb",
]

if __name__ == "__main__":
    raise SystemExit(main())
