"""Validate a local IQuest-Q1 snapshot and runtime without starting model workers."""

import argparse
import json
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def weights(directory):
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        files = set(json.loads(index.read_text())["weight_map"].values())
        require(files, f"Empty index at {index}")
    else:
        files = {"model.safetensors"}
    for name in sorted(files):
        relative = Path(name)
        require(
            not relative.is_absolute() and ".." not in relative.parts, "Invalid relative shard path"
        )
        path = directory / name
        require(path.is_file() and path.stat().st_size > 0, f"Missing or empty shard: {path}")
    return len(files)


def snapshot(directory):
    config = json.loads((directory / "config.json").read_text())
    draft = json.loads((directory / "mtp" / "config.json").read_text())
    require((directory / "tokenizer.json").is_file(), "Missing tokenizer.json")
    for key, value in {
        "model_type": "iquest_q1",
        "hidden_size": 3072,
        "num_hidden_layers": 88,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "intermediate_size": 1536,
        "sliding_window": 4096,
    }.items():
        require(config.get(key) == value, f"Expected {key}={value}")
    require(config["max_position_embeddings"] >= 65536, "Target context is too short")
    require(draft.get("model_type") == "iquest_q1_mtp", "Wrong draft model type")
    require(draft.get("target_config") == config, "Draft target_config mismatch")
    require(
        draft.get("num_target_layers") == config["num_hidden_layers"], "Draft layer count mismatch"
    )
    require(draft.get("num_draft_slots", 0) >= 3, "The decoder uses three draft slots")
    require(draft.get("sliding_window") == 512, "Expected a 512-token draft window")
    require(draft["max_position_embeddings"] >= 65536, "Draft context is too short")
    return weights(directory), weights(directory / "mtp")


def runtime():
    import torch
    import triton
    import tokenizers
    import safetensors

    for package in (torch, triton, tokenizers, safetensors):
        print(package.__name__, package.__version__)
    require(hasattr(torch, "_grouped_mm"), "This engine uses torch._grouped_mm")
    require(torch.distributed.is_nccl_available(), "NCCL support required")
    require(torch.cuda.device_count() >= 8, "Eight visible GPUs required")
    for i in range(8):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name}, {props.total_memory / 2**30:.1f} GiB")
        require(props.major >= 9, "Kernels target Hopper-class GPUs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, type=Path, help="Path to the original BF16 snapshot"
    )
    parser.add_argument(
        "--files-only", action="store_true", help="Skip package and hardware checks"
    )
    args = parser.parse_args()
    try:
        target, draft = snapshot(args.model)
        print(f"Found {target} target and {draft} draft weight files.")
        if not args.files_only:
            runtime()
    except (KeyError, TypeError, ValueError, OSError, ImportError, RuntimeError) as error:
        sys.exit(f"Preflight failed: {error}")
    print(
        "Basic checks passed. Tensor names, shapes, dtypes and graph capture are checked at launch."
    )


if __name__ == "__main__":
    main()
