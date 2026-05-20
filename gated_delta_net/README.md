# Standalone Qwen3.5 Gated DeltaNet

This folder contains a standalone PyTorch implementation of the Qwen3.5 Gated DeltaNet prefill and cached token-decode paths in `model.py`, plus `main.py`, which compares it against the Hugging Face implementation for `Qwen/Qwen3.5-0.8B`.

The causal depthwise convolution is expressed as one dense 2D matmul.

## Qwen3.5-0.8B Dimensions

Run the parity check from the repo root:

```bash
python -m gated_delta_net.main
```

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
cache_params:   GatedDeltaNetCache or None
output:         [B, T, H]
```

`attention_mask` follows the Hugging Face prefill behavior: when present for a multi-batch, multi-token input, masked token states are zeroed before projection.

## Cache State Dimensions

The standalone cache mirrors the Hugging Face linear-attention cache state for one layer.

```text
conv_states:      [B, C, kernel_size] = [B, 6144, 4]
recurrent_states: [B, NV, DK, DV]     = [B, 16, 128, 128]
```

`conv_states` stores the most recent projected QKV inputs before convolution. `recurrent_states` stores the DeltaNet memory used by token-by-token decode.

After a prefill call with `cache_params`, both states are populated. Later single-token calls reuse them:

```text
prefill input: [B, T, H]
decode input:  [B, 1, H]
decode output: [B, 1, H]
```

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

For `main.py` defaults, `B = 1` and `T = 64`:

```text
input_2d:  [64, 24576]
weight_2d: [24576, 6144]
output_2d: [64, 6144]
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

For cached single-token decode, the same 2D weight is used with one row per batch item:

```text
new_projected_token: [B, C, 1]
old_conv_state:      [B, C, Kc]
cat_state_and_token: [B, C, Kc + 1]
updated_conv_state:  [B, C, Kc]

decode_window: [B, C, Kc]
input_2d:      [B, C * Kc] = [B, 24576]
weight_2d:     [C * Kc, C] = [24576, 6144]
output_2d:     [B, C]      = [B, 6144]
output_final:  [B, C, 1]
```

## High-Level Pseudocode

```text
function gated_delta_net(hidden_states, cache=None):
    # hidden_states: [B, T, H]

    hidden_states = apply_attention_mask(hidden_states)
    B, T, H = hidden_states.shape
    has_cache = cache is not None and cache.has_previous_state(layer_idx)

    # Project input into concatenated query/key/value stream.
    mixed_qkv = in_proj_qkv(hidden_states)
    # mixed_qkv: [B, T, C], C = K + K + V

    z    = reshape(in_proj_z(hidden_states), [B, T, NV, DV])
    beta = sigmoid(in_proj_b(hidden_states))
    a    = in_proj_a(hidden_states)

    # Depthwise causal convolution over time, expressed as 2D matmul.
    mixed_qkv = transpose(mixed_qkv, dims=(1, 2))
    # mixed_qkv: [B, C, T]

    if has_cache and T == 1:
        mixed_qkv = causal_conv_cached_step(mixed_qkv, cache.conv_states)
        # mixed_qkv: [B, C, 1]
    else:
        if has_cache:
            mixed_qkv = concat(cache.conv_states, mixed_qkv, dim=time)

        if cache is not None:
            cache.conv_states = last_kernel_size_tokens(mixed_qkv)

        padded = left_pad(mixed_qkv, size=kernel_size - 1)
        windows = unfold(padded, dim=time, size=kernel_size, step=1)
        # windows: [B, C, effective_T, kernel_size]

        input_2d = reshape(transpose(windows), [B * effective_T, C * kernel_size])
        weight_2d = dense_block_diag(conv1d.weight)
        output_2d = input_2d @ weight_2d
        mixed_qkv = transpose(reshape(output_2d, [B, effective_T, C]))

        if has_cache:
            mixed_qkv = mixed_qkv[:, :, -T:]

    mixed_qkv = silu(mixed_qkv)
    # mixed_qkv: [B, C, T]

    mixed_qkv = transpose(mixed_qkv, dims=(1, 2))
    # mixed_qkv: [B, T, C]

    # Split and reshape heads.
    query, key, value = split(mixed_qkv, sizes=[K, K, V], dim=-1)

    query = reshape(query, [B, T, NK, DK])
    key   = reshape(key,   [B, T, NK, DK])
    value = reshape(value, [B, T, NV, DV])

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

    if has_cache and T == 1:
        core, recurrent_state = recurrent_gated_delta_rule(
            query, key, value, g, beta, initial_state=cache.recurrent_states
        )
    else:
        core, recurrent_state = chunk_gated_delta_rule(
            query, key, value, g, beta,
            initial_state=cache.recurrent_states if has_cache else None,
            chunk_size=64,
            use_qk_l2norm=True,
        )

    if cache is not None:
        cache.recurrent_states = recurrent_state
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

## Token Decode Recurrent Rule Pseudocode

For cached single-token decode, the layer uses the recurrent form of the delta rule.

```text
function recurrent_gated_delta_rule(query, key, value, g, beta, recurrent_state):
    # query:           [B, 1, NV, DK]
    # key:             [B, 1, NV, DK]
    # value:           [B, 1, NV, DV]
    # g:               [B, 1, NV]
    # beta:            [B, 1, NV]
    # recurrent_state: [B, NV, DK, DV]

    query = l2norm(query, dim=-1) / sqrt(DK)
    key   = l2norm(key,   dim=-1)

    q = query[:, 0]
    k = key[:, 0]
    v = value[:, 0]
    gate_decay = exp(g[:, 0])
    beta_t = beta[:, 0]
    # q:          [B, NV, DK]
    # k:          [B, NV, DK]
    # v:          [B, NV, DV]
    # gate_decay: [B, NV]
    # beta_t:     [B, NV]

    recurrent_state = recurrent_state * gate_decay[..., None, None]
    # recurrent_state: [B, NV, DK, DV]

    value_from_memory = sum(recurrent_state * k[..., None], dim=DK)
    # value_from_memory: [B, NV, DV]

    delta = (v - value_from_memory) * beta_t[..., None]
    # delta: [B, NV, DV]

    recurrent_state = recurrent_state + k[..., None] * delta[..., None, :]
    # recurrent_state: [B, NV, DK, DV]

    output = sum(recurrent_state * q[..., None], dim=DK)
    # output: [B, NV, DV]

    output = reshape(output, [B, 1, NV, DV])
    return output, recurrent_state
```

## Weight Copying

`main.py` downloads only the tensors for one Hugging Face linear-attention layer and loads the matching state dict into both modules:

```text
model.language_model.layers.0.linear_attn.*
```

The standalone module parameter names intentionally mirror the Hugging Face module names, so `load_state_dict(..., strict=True)` can be used directly.
