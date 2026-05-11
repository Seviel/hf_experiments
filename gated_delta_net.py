from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class GatedDeltaNetConfig:
    hidden_size: int
    linear_num_value_heads: int
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int = 4
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6

    @classmethod
    def from_hf_config(cls, config: Any) -> "GatedDeltaNetConfig":
        return cls(
            hidden_size=config.hidden_size,
            linear_num_value_heads=config.linear_num_value_heads,
            linear_num_key_heads=config.linear_num_key_heads,
            linear_key_head_dim=config.linear_key_head_dim,
            linear_value_head_dim=config.linear_value_head_dim,
            linear_conv_kernel_dim=config.linear_conv_kernel_dim,
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
        )


class RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


class DepthwiseCausalConv1dMatmul(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))

    def _block_diagonal_weight(self, weight: torch.Tensor) -> torch.Tensor:
        channels = weight.shape[0]
        weight_2d = weight.new_zeros(channels * self.kernel_size, channels)
        channel_idx = torch.arange(channels, device=weight.device)
        kernel_idx = torch.arange(self.kernel_size, device=weight.device)
        row_idx = channel_idx[:, None] * self.kernel_size + kernel_idx[None, :]
        col_idx = channel_idx[:, None].expand(channels, self.kernel_size)
        weight_2d[row_idx.reshape(-1), col_idx.reshape(-1)] = weight.reshape(-1)
        return weight_2d

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[1] != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {hidden_states.shape[1]}.")

        input_dtype = hidden_states.dtype
        batch_size, _, seq_len = hidden_states.shape

        hidden_states = F.pad(hidden_states, (self.kernel_size - 1, 0))
        windows = hidden_states.unfold(dimension=-1, size=self.kernel_size, step=1)
        input_2d = windows.permute(0, 2, 1, 3).reshape(batch_size * seq_len, self.channels * self.kernel_size)
        weight_2d = self._block_diagonal_weight(self.weight[:, 0])
        output_2d = input_2d.to(weight_2d.dtype) @ weight_2d
        return output_2d.reshape(batch_size, seq_len, self.channels).transpose(1, 2).to(input_dtype)

    def cached_step(self, hidden_states: torch.Tensor, conv_state: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[1] != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {hidden_states.shape[1]}.")
        if hidden_states.shape[-1] != 1:
            raise ValueError(f"cached_step expects one token, got sequence length {hidden_states.shape[-1]}.")

        input_dtype = hidden_states.dtype
        batch_size = hidden_states.shape[0]
        hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(self.weight.dtype)
        conv_state.copy_(hidden_states_new[:, :, -conv_state.shape[-1] :])

        window = hidden_states_new[:, :, -self.kernel_size :]
        input_2d = window.reshape(batch_size, self.channels * self.kernel_size)
        weight_2d = self._block_diagonal_weight(self.weight[:, 0])
        output_2d = input_2d.to(weight_2d.dtype) @ weight_2d
        return output_2d.reshape(batch_size, self.channels, 1).to(input_dtype)


class GatedDeltaNetCacheLayer:
    def __init__(self) -> None:
        self.conv_states: torch.Tensor | None = None
        self.recurrent_states: torch.Tensor | None = None
        self.has_previous_state = False

    def update_conv_state(self, conv_states: torch.Tensor) -> torch.Tensor:
        if self.conv_states is None:
            self.conv_states = torch.zeros_like(conv_states)

        if not self.has_previous_state:
            self.conv_states.copy_(conv_states)
            self.has_previous_state = True
            return self.conv_states

        num_new_tokens = conv_states.shape[-1]
        conv_kernel_size = self.conv_states.shape[-1]
        if num_new_tokens >= conv_kernel_size:
            self.conv_states.copy_(conv_states[..., -conv_kernel_size:])
        else:
            new_conv_states = self.conv_states.roll(shifts=-num_new_tokens, dims=-1)
            new_conv_states[:, :, -num_new_tokens:] = conv_states
            self.conv_states.copy_(new_conv_states)
        return self.conv_states

    def update_recurrent_state(self, recurrent_states: torch.Tensor) -> torch.Tensor:
        if self.recurrent_states is None:
            self.recurrent_states = torch.zeros_like(recurrent_states)
        self.recurrent_states.copy_(recurrent_states)
        return self.recurrent_states

    def reset(self) -> None:
        if self.conv_states is not None:
            self.conv_states.zero_()
        if self.recurrent_states is not None:
            self.recurrent_states.zero_()
        self.has_previous_state = False


class GatedDeltaNetCache:
    def __init__(self) -> None:
        self.layers: list[GatedDeltaNetCacheLayer] = []

    def _ensure_layer(self, layer_idx: int) -> GatedDeltaNetCacheLayer:
        while len(self.layers) <= layer_idx:
            self.layers.append(GatedDeltaNetCacheLayer())
        return self.layers[layer_idx]

    def has_previous_state(self, layer_idx: int) -> bool:
        if layer_idx >= len(self.layers):
            return False
        return self.layers[layer_idx].has_previous_state

    def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self._ensure_layer(layer_idx).update_conv_state(conv_states)

    def update_recurrent_state(self, recurrent_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self._ensure_layer(layer_idx).update_recurrent_state(recurrent_states)

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()


def apply_mask_to_padding_states(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


class GatedDeltaNet(nn.Module):
    def __init__(self, config: GatedDeltaNetConfig, layer_idx: int = 0) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"Only the silu activation is implemented, got {config.hidden_act!r}.")

        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = DepthwiseCausalConv1dMatmul(
            channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.num_v_heads).uniform_(0, 16)))
        self.norm = RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    @classmethod
    def from_hf_module(cls, hf_module: nn.Module) -> "GatedDeltaNet":
        config = GatedDeltaNetConfig(
            hidden_size=hf_module.hidden_size,
            linear_num_value_heads=hf_module.num_v_heads,
            linear_num_key_heads=hf_module.num_k_heads,
            linear_key_head_dim=hf_module.head_k_dim,
            linear_value_head_dim=hf_module.head_v_dim,
            linear_conv_kernel_dim=hf_module.conv_kernel_size,
            hidden_act=hf_module.activation,
            rms_norm_eps=hf_module.layer_norm_epsilon,
        )
        module = cls(config, layer_idx=hf_module.layer_idx)
        module.load_state_dict(hf_module.state_dict(), strict=True)
        return module

    def copy_weights_from_hf(self, hf_module: nn.Module) -> None:
        self.load_state_dict(hf_module.state_dict(), strict=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache_params: GatedDeltaNetCache | None = None,
    ) -> torch.Tensor:
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)

        if use_precomputed_states:
            conv_state = cache_params.layers[self.layer_idx].conv_states
            recurrent_state = cache_params.layers[self.layer_idx].recurrent_states

        mixed_qkv = self.in_proj_qkv(hidden_states)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = self.in_proj_b(hidden_states).sigmoid()
        a = self.in_proj_a(hidden_states)

        if use_precomputed_states and seq_len == 1:
            if conv_state is None or recurrent_state is None:
                raise ValueError("Cached decode requires initialized conv and recurrent states.")
            mixed_qkv = F.silu(self.conv1d.cached_step(mixed_qkv, conv_state))
        else:
            if use_precomputed_states:
                if conv_state is None:
                    raise ValueError("Cached continuation requires initialized conv state.")
                mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
            if cache_params is not None:
                new_conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
                cache_params.update_conv_state(new_conv_state, self.layer_idx)
            mixed_qkv = F.silu(self.conv1d(mixed_qkv))
            if use_precomputed_states:
                mixed_qkv = mixed_qkv[:, :, -seq_len:]

        mixed_qkv = mixed_qkv.transpose(1, 2)

        query, key, value = torch.split(
            mixed_qkv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        if self.num_v_heads // self.num_k_heads > 1:
            repeats = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(repeats, dim=2)
            key = key.repeat_interleave(repeats, dim=2)

        if use_precomputed_states and seq_len == 1:
            core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if use_precomputed_states else None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )

        if cache_params is not None:
            if last_recurrent_state is None:
                raise ValueError("Cache update requested but no recurrent state was returned.")
            cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)
