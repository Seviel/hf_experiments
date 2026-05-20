# Standalone Model Parity Experiments

This repo contains small standalone PyTorch implementations that are checked against Hugging Face reference modules.

## Folders

- `gated_delta_net/`: Qwen3.5 Gated DeltaNet layer parity, including prefill and cached token decode.
- `bert_base/`: full BERT base encoder model parity against `bert-base-uncased`.

## Setup

Install the shared requirements once from the repo root:

```bash
pip install -r requirements.txt
```

Run each comparison from the repo root:

```bash
python -m gated_delta_net.main
python -m bert_base.main
```
