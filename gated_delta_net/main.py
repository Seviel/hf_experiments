from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import safe_open
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from gated_delta_net.model import GatedDeltaNet, GatedDeltaNetCache, GatedDeltaNetConfig


DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare standalone GatedDeltaNet with Hugging Face Qwen3.5.")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--layer-idx", type=int, default=None, help="Defaults to the first linear-attention layer.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--decode-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser.parse_args()


def get_text_config(model_id: str, revision: str | None):
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    return config.text_config if hasattr(config, "text_config") else config


def choose_linear_layer(text_config, requested_layer_idx: int | None) -> int:
    if requested_layer_idx is not None:
        if text_config.layer_types[requested_layer_idx] != "linear_attention":
            raise ValueError(f"Layer {requested_layer_idx} is {text_config.layer_types[requested_layer_idx]!r}.")
        return requested_layer_idx

    for idx, layer_type in enumerate(text_config.layer_types):
        if layer_type == "linear_attention":
            return idx
    raise ValueError("No linear_attention layer found in the model config.")


def load_weight_index(model_id: str, revision: str | None) -> dict[str, str]:
    index_path = hf_hub_download(model_id, "model.safetensors.index.json", revision=revision)
    with Path(index_path).open("r", encoding="utf-8") as f:
        index = json.load(f)
    return index["weight_map"]


def find_checkpoint_key(weight_map: dict[str, str], layer_idx: int, local_key: str) -> str:
    preferred_prefixes = (
        f"model.language_model.layers.{layer_idx}.linear_attn.",
        f"language_model.layers.{layer_idx}.linear_attn.",
        f"model.layers.{layer_idx}.linear_attn.",
        f"layers.{layer_idx}.linear_attn.",
    )
    for prefix in preferred_prefixes:
        full_key = prefix + local_key
        if full_key in weight_map:
            return full_key

    suffix = f"layers.{layer_idx}.linear_attn.{local_key}"
    matches = [key for key in weight_map if key.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise KeyError(f"Could not find checkpoint tensor for {local_key!r}.")
    raise KeyError(f"Ambiguous checkpoint tensor for {local_key!r}: {matches}")


def load_hf_linear_attn_state(
    model_id: str,
    revision: str | None,
    layer_idx: int,
    local_keys: list[str],
) -> dict[str, torch.Tensor]:
    weight_map = load_weight_index(model_id, revision)
    checkpoint_to_local: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for local_key in local_keys:
        checkpoint_key = find_checkpoint_key(weight_map, layer_idx, local_key)
        checkpoint_to_local[weight_map[checkpoint_key]].append((local_key, checkpoint_key))

    state: dict[str, torch.Tensor] = {}
    for filename, keys in checkpoint_to_local.items():
        shard_path = hf_hub_download(model_id, filename, revision=revision)
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            for local_key, checkpoint_key in keys:
                state[local_key] = shard.get_tensor(checkpoint_key)

    return state


def compare_outputs(
    label: str,
    hf_output: torch.Tensor,
    standalone_output: torch.Tensor,
    atol: float,
    rtol: float,
) -> bool:
    diff = (hf_output - standalone_output).abs()
    max_abs = diff.max().item()
    max_rel = (diff / hf_output.abs().clamp_min(1e-8)).max().item()
    passed = torch.allclose(hf_output, standalone_output, atol=atol, rtol=rtol)

    print(f"{label}_max_abs_diff: {max_abs:.8g}")
    print(f"{label}_max_rel_diff: {max_rel:.8g}")
    print(f"{label}_result: {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> None:
    args = parse_args()
    dtype = DTYPES[args.dtype]
    device = torch.device(args.device)

    torch.manual_seed(args.seed)
    text_config = get_text_config(args.model_id, args.revision)
    layer_idx = choose_linear_layer(text_config, args.layer_idx)

    hf_module = Qwen3_5GatedDeltaNet(text_config, layer_idx=layer_idx).to(device=device, dtype=dtype).eval()
    state = load_hf_linear_attn_state(
        args.model_id,
        args.revision,
        layer_idx,
        list(hf_module.state_dict().keys()),
    )
    hf_module.load_state_dict(state, strict=True)
    hf_module.to(device=device, dtype=dtype)

    standalone_config = GatedDeltaNetConfig.from_hf_config(text_config)
    standalone_module = GatedDeltaNet(standalone_config, layer_idx=layer_idx).to(device=device, dtype=dtype).eval()
    standalone_module.copy_weights_from_hf(hf_module)

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    total_seq_len = args.seq_len + args.decode_steps
    hidden_states = torch.randn(
        args.batch_size,
        total_seq_len,
        text_config.hidden_size,
        generator=generator,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)

    with torch.inference_mode():
        prefill_hidden_states = hidden_states[:, : args.seq_len]
        decode_hidden_states = hidden_states[:, args.seq_len :]

        hf_prefill_output = hf_module(hidden_states=prefill_hidden_states, attention_mask=None)
        standalone_prefill_output = standalone_module(prefill_hidden_states, attention_mask=None)

        hf_cache = DynamicCache(config=text_config)
        standalone_cache = GatedDeltaNetCache()
        hf_cached_outputs = [
            hf_module(hidden_states=prefill_hidden_states, cache_params=hf_cache, attention_mask=None)
        ]
        standalone_cached_outputs = [
            standalone_module(prefill_hidden_states, attention_mask=None, cache_params=standalone_cache)
        ]

        for step in range(args.decode_steps):
            token_hidden_states = decode_hidden_states[:, step : step + 1]
            hf_cached_outputs.append(
                hf_module(hidden_states=token_hidden_states, cache_params=hf_cache, attention_mask=None)
            )
            standalone_cached_outputs.append(
                standalone_module(token_hidden_states, attention_mask=None, cache_params=standalone_cache)
            )

        hf_cached_output = torch.cat(hf_cached_outputs, dim=1)
        standalone_cached_output = torch.cat(standalone_cached_outputs, dim=1)

    print(f"model_id: {args.model_id}")
    print(f"layer_idx: {layer_idx}")
    print(
        f"shape: batch={args.batch_size}, prefill_seq={args.seq_len}, "
        f"decode_steps={args.decode_steps}, hidden={text_config.hidden_size}"
    )
    print(f"dtype: {args.dtype}")
    print(f"tolerance: atol={args.atol:g}, rtol={args.rtol:g}")

    prefill_passed = compare_outputs(
        "prefill",
        hf_prefill_output,
        standalone_prefill_output,
        args.atol,
        args.rtol,
    )
    cache_passed = compare_outputs(
        "cached_decode",
        hf_cached_output,
        standalone_cached_output,
        args.atol,
        args.rtol,
    )
    passed = prefill_passed and cache_passed
    print(f"result: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
