from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import BertModel

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from bert_base.model import BertBaseConfig, BertBaseModel


DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare standalone full BERT base with Hugging Face BertModel.")
    parser.add_argument("--model-id", default="bert-base-uncased")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--pad-tokens", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser.parse_args()


def load_hf_model(model_id: str, revision: str | None) -> BertModel:
    try:
        return BertModel.from_pretrained(model_id, revision=revision, attn_implementation="eager")
    except TypeError:
        return BertModel.from_pretrained(model_id, revision=revision)


def make_inputs(
    config,
    batch_size: int,
    seq_len: int,
    pad_tokens: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(batch_size, seq_len),
        generator=generator,
        dtype=torch.long,
    )
    token_type_ids = torch.randint(
        low=0,
        high=config.type_vocab_size,
        size=(batch_size, seq_len),
        generator=generator,
        dtype=torch.long,
    )
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

    if pad_tokens > 0:
        pad_tokens = min(pad_tokens, seq_len)
        attention_mask[:, -pad_tokens:] = 0
        input_ids[:, -pad_tokens:] = config.pad_token_id
        token_type_ids[:, -pad_tokens:] = 0

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "token_type_ids": token_type_ids.to(device),
    }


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
    hf_model = load_hf_model(args.model_id, args.revision).to(device=device, dtype=dtype).eval()
    standalone_config = BertBaseConfig.from_hf_config(hf_model.config)
    standalone_model = BertBaseModel(
        standalone_config,
        add_pooling_layer=hf_model.pooler is not None,
    ).to(device=device, dtype=dtype).eval()
    standalone_model.copy_weights_from_hf(hf_model)

    inputs = make_inputs(
        hf_model.config,
        args.batch_size,
        args.seq_len,
        args.pad_tokens,
        args.seed,
        device,
    )

    with torch.inference_mode():
        hf_outputs = hf_model(**inputs, return_dict=True)
        standalone_outputs = standalone_model(**inputs, return_dict=True)

    print(f"model_id: {args.model_id}")
    print(f"shape: batch={args.batch_size}, seq={args.seq_len}, hidden={hf_model.config.hidden_size}")
    print(f"dtype: {args.dtype}")
    print(f"tolerance: atol={args.atol:g}, rtol={args.rtol:g}")

    hidden_passed = compare_outputs(
        "last_hidden_state",
        hf_outputs.last_hidden_state,
        standalone_outputs.last_hidden_state,
        args.atol,
        args.rtol,
    )

    pooler_passed = True
    if hf_outputs.pooler_output is not None and standalone_outputs.pooler_output is not None:
        pooler_passed = compare_outputs(
            "pooler_output",
            hf_outputs.pooler_output,
            standalone_outputs.pooler_output,
            args.atol,
            args.rtol,
        )

    passed = hidden_passed and pooler_passed
    print(f"result: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
