# Standalone BERT Base

This folder contains a standalone PyTorch implementation of the full BERT base encoder stack in `model.py`, plus `main.py`, which compares it against Hugging Face `BertModel` for `bert-base-uncased`.

The implementation covers the BERT embeddings, all 12 Transformer encoder layers, and the pooler. Parameter names intentionally match Hugging Face `BertModel`, so weights can be copied with `load_state_dict(..., strict=True)`.

## Run

From the repo root:

```bash
python -m bert_base.main
```

For a faster smoke test, point the same script at a tiny BERT checkpoint:

```bash
python -m bert_base.main --model-id hf-internal-testing/tiny-random-bert --seq-len 8 --batch-size 2 --pad-tokens 1
```

## BERT Base Dimensions

For `bert-base-uncased`:

```text
B  = batch size
T  = sequence length
H  = hidden_size           = 768
L  = num_hidden_layers     = 12
NH = num_attention_heads   = 12
DH = H / NH                = 64
I  = intermediate_size     = 3072
V  = vocab_size            = 30522
P  = max_position_embeddings = 512
TT = type_vocab_size       = 2
```

## Inputs And Outputs

```text
input_ids:         [B, T]
attention_mask:    [B, T]
token_type_ids:    [B, T]
last_hidden_state: [B, T, H]
pooler_output:     [B, H]
```

`attention_mask` follows Hugging Face BERT semantics: `1` keeps a key token visible and `0` masks it from attention.
