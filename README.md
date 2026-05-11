# Standalone Qwen3.5 Gated DeltaNet

This repo contains a standalone PyTorch implementation of the Qwen3.5 Gated DeltaNet prefill path in `gated_delta_net.py`, plus `main.py`, which compares it against the Hugging Face implementation for `Qwen/Qwen3.5-0.8B`.

The standalone module currently supports full-sequence prefill only. It does not implement the autoregressive cache path.

## Qwen3.5-0.8B Dimensions

For `Qwen/Qwen3.5-0.8B`, the first linear-attention layer uses:

```text
B  = batch size
T  = sequence length
H  = hidden_size                 = 1024
NK = linear_num_key_heads        = 16
NV = linear_num_value_heads      = 16
DK = linear_key_head_dim         = 128
DV = linear_value_head_dim       = 128
K  = NK * DK                     = 2048
V  = NV * DV                     = 2048
C  = 2 * K + V                   = 6144
kernel_size                      = 4
chunk_size                       = 64
```

## Inputs And Output

```text
hidden_states:  [B, T, H]
attention_mask: [B, T] or None
output:         [B, T, H]
```

`attention_mask` follows the Hugging Face prefill behavior: when present for a multi-batch, multi-token input, masked token states are zeroed before projection.

## 2D Matmul Causal Conv Dimensions

The depthwise causal conv is lowered into one dense 2D matmul. The dense weight is block diagonal: each output channel reads only its own `kernel_size` input-window values.

```text
mixed_qkv before conv: [B, C, T]
padded:                [B, C, T + kernel_size - 1]
windows:               [B, C, T, kernel_size]
```

Then:

```text
Kc = kernel_size = 4

input_2d = reshape(transpose(windows), [B * T, C * Kc])
weight_2d = dense_block_diag(conv1d.weight)
output_2d = input_2d @ weight_2d
```

Shapes:

```text
input_2d:     [B * T, C * Kc]
weight_2d:    [C * Kc, C]
output_2d:    [B * T, C]
output_final: [B, C, T]
```

For Qwen3.5-0.8B:

```text
C = 6144
Kc = 4
C * Kc = 24576

input_2d:  [B * T, 24576]
weight_2d: [24576, 6144]
output_2d: [B * T, 6144]
```

For `main.py` defaults, `B = 2` and `T = 17`:

```text
input_2d:  [34, 24576]
weight_2d: [24576, 6144]
output_2d: [34, 6144]
```

The original Hugging Face conv weight is:

```text
conv1d.weight: [6144, 1, 4]
```

The dense 2D matrix places `conv1d.weight[c, 0, k]` at:

```text
weight_2d[c * Kc + k, c]
```

All other entries are zero.

## High-Level Pseudocode

```text
function gated_delta_net_prefill(hidden_states):
    # hidden_states: [B, T, H]

    hidden_states = apply_attention_mask(hidden_states)
    B, T, H = hidden_states.shape

    # Project input into concatenated query/key/value stream.
    mixed_qkv = in_proj_qkv(hidden_states)
    # mixed_qkv: [B, T, C], C = K + K + V

    # Depthwise causal convolution over time, expressed as 2D matmuls.
    mixed_qkv = transpose(mixed_qkv, dims=(1, 2))
    # mixed_qkv: [B, C, T]

    padded = left_pad(mixed_qkv, size=kernel_size - 1)
    # padded: [B, C, T + kernel_size - 1]

    windows = unfold(padded, dim=time, size=kernel_size, step=1)
    # windows: [B, C, T, kernel_size]

    input_2d = reshape(transpose(windows), [B * T, C * kernel_size])
    # input_2d: [B * T, C * kernel_size]

    weight_2d = dense_block_diag(conv1d.weight)
    # weight_2d: [C * kernel_size, C]

    output_2d = input_2d @ weight_2d
    # output_2d: [B * T, C]

    mixed_qkv = transpose(reshape(output_2d, [B, T, C]))
    mixed_qkv = silu(mixed_qkv)
    # mixed_qkv: [B, C, T]

    mixed_qkv = transpose(mixed_qkv, dims=(1, 2))
    # mixed_qkv: [B, T, C]

    # Split and reshape heads.
    query, key, value = split(mixed_qkv, sizes=[K, K, V], dim=-1)

    query = reshape(query, [B, T, NK, DK])
    key   = reshape(key,   [B, T, NK, DK])
    value = reshape(value, [B, T, NV, DV])

    # Extra projections used by the delta rule and gated output norm.
    z    = reshape(in_proj_z(hidden_states), [B, T, NV, DV])
    beta = sigmoid(in_proj_b(hidden_states))
    a    = in_proj_a(hidden_states)
    # z:    [B, T, NV, DV]
    # beta: [B, T, NV]
    # a:    [B, T, NV]

    # Per-head decay.
    g = -exp(A_log) * softplus(a + dt_bias)
    # A_log:   [NV]
    # dt_bias: [NV]
    # g:       [B, T, NV]

    # If value heads outnumber key heads, repeat query/key heads.
    if NV > NK:
        query = repeat_interleave(query, repeats=NV / NK, dim=2)
        key   = repeat_interleave(key,   repeats=NV / NK, dim=2)
    # query: [B, T, NV, DK]
    # key:   [B, T, NV, DK]

    core = chunk_gated_delta_rule(
        query=query,
        key=key,
        value=value,
        g=g,
        beta=beta,
        chunk_size=64,
        use_qk_l2norm=True,
    )
    # core: [B, T, NV, DV]

    # Head-wise gated RMSNorm.
    core = reshape(core, [B * T * NV, DV])
    z    = reshape(z,    [B * T * NV, DV])

    core = rms_norm(core) * silu(z)
    # core: [B * T * NV, DV]

    core = reshape(core, [B, T, V])
    # core: [B, T, NV * DV]

    output = out_proj(core)
    # output: [B, T, H]

    return output
```

## Chunk Gated Delta Rule Pseudocode

The core recurrence is evaluated in chunks of 64 tokens to match the Hugging Face torch fallback.

```text
function chunk_gated_delta_rule(query, key, value, g, beta):
    # query: [B, T, NV, DK]
    # key:   [B, T, NV, DK]
    # value: [B, T, NV, DV]
    # g:     [B, T, NV]
    # beta:  [B, T, NV]

    query = l2norm(query, dim=-1)
    key   = l2norm(key,   dim=-1)

    # Move heads before sequence.
    query, key, value, beta, g = transpose_to_heads_first(...)
    # query: [B, NV, T, DK]
    # key:   [B, NV, T, DK]
    # value: [B, NV, T, DV]
    # beta:  [B, NV, T]
    # g:     [B, NV, T]

    query = query / sqrt(DK)

    # Pad T to a multiple of chunk_size and reshape into chunks.
    query = reshape(query, [B, NV, num_chunks, chunk_size, DK])
    key   = reshape(key,   [B, NV, num_chunks, chunk_size, DK])
    value = reshape(value, [B, NV, num_chunks, chunk_size, DV])
    beta  = reshape(beta,  [B, NV, num_chunks, chunk_size])
    g     = reshape(g,     [B, NV, num_chunks, chunk_size])

    v_beta = value * beta[..., None]
    k_beta = key   * beta[..., None]

    # Build intra-chunk decay and delta transforms.
    cumulative_g = cumsum(g, dim=-1)
    decay_mask = exp(cumulative_g[i] - cumulative_g[j]) for j <= i

    attn = -(k_beta @ transpose(key)) * decay_mask
    attn = strictly_lower_triangular_transform(attn)
    attn = attn + identity

    transformed_value = attn @ v_beta
    transformed_key   = attn @ (k_beta * exp(cumulative_g)[..., None])

    recurrent_state = zeros([B, NV, DK, DV])
    output = zeros([B, NV, num_chunks, chunk_size, DV])

    for each chunk c:
        q_c = query[:, :, c]
        k_c = key[:, :, c]
        v_c = transformed_value[:, :, c]

        # Read old recurrent memory and remove already-accounted value.
        v_from_state = transformed_key[:, :, c] @ recurrent_state
        v_new = v_c - v_from_state

        # Combine recurrent contribution and intra-chunk contribution.
        recurrent_output = (q_c * exp(cumulative_g[:, :, c])[..., None]) @ recurrent_state
        chunk_output = (q_c @ transpose(k_c) * decay_mask[:, :, c]) @ v_new
        output[:, :, c] = recurrent_output + chunk_output

        # Update recurrent memory for later chunks.
        recurrent_state =
            recurrent_state * exp(cumulative_g[:, :, c, -1])
            + weighted_key_value_update(k_c, v_new, cumulative_g[:, :, c])

    output = reshape(output, [B, NV, padded_T, DV])
    output = output[:, :, :T]
    output = transpose(output, dims=(1, 2))
    # output: [B, T, NV, DV]

    return output
```

## Weight Copying

`main.py` downloads only the tensors for one Hugging Face linear-attention layer and loads the matching state dict into both modules:

```text
model.language_model.layers.0.linear_attn.*
```

The standalone module parameter names intentionally mirror the Hugging Face module names, so `load_state_dict(..., strict=True)` can be used directly.
