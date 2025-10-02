import jax
import jax.numpy as jnp
import equinox
from typing import Sequence, Optional
import einops
import jax.nn

from models.einsum import Einsum
import models.lora as lora
from models.rms_norm import RMSNorm
from models.config import Config, QueryPreAttnNorm, AttentionType

BIG_NEG = -2.3819763e38


def _apply_rope(x, *, positions, base_frequency=10_000, rope_scale_factor=1.0):
    """RoPE for [B, T, H, D]."""
    # Apply rope_scale_factor to positions
    scaled_positions = positions * rope_scale_factor
    freq_exponents = (2.0 / x.shape[-1]) * jnp.arange(x.shape[-1] // 2, dtype=jnp.float32)
    timescale = base_frequency**freq_exponents
    radians = einops.rearrange(scaled_positions, "b t -> b t 1") / einops.rearrange(timescale, "d -> 1 1 d")
    radians = einops.rearrange(radians, "b t d -> b t 1 d")
    sin, cos = jnp.sin(radians), jnp.cos(radians)
    x1, x2 = einops.unpack(x, [[x.shape[-1] // 2], [x.shape[-1] // 2]], "b t h *")
    res = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return res.astype(x.dtype)


def _create_sliding_mask(positions, window_size):
    # positions: [B, L]
    positions_query = einops.rearrange(positions, "b l -> b l 1")      # [B, L, 1]
    positions_key = einops.rearrange(positions, "b l -> b 1 l")        # [B, 1, L]
    mask = (positions_key > positions_query - window_size) & (
        positions_key < positions_query + window_size
    )
    return mask

class Attention(equinox.Module):
    configs: Sequence[Config] = equinox.field(static=True)
    layer_idx: int = equinox.field(static=False)
    q_einsum: Einsum = equinox.field(static=False)
    kv_einsum: Einsum = equinox.field(static=False)
    expert_q_einsums: Sequence[Einsum] = equinox.field(static=False)
    expert_kv_einsums: Sequence[Einsum] = equinox.field(static=False)
    
    attn_vec_einsum: Einsum = equinox.field(static=False)
    expert_attn_vec_einsums: Sequence[Einsum] = equinox.field(static=False)
    
    q_norm: equinox.Module = equinox.field(static=False)
    k_norm: equinox.Module = equinox.field(static=False)
    
    
    def __init__(self, configs: Sequence[Config], layer_idx: int = 0):
        assert all(config.head_dim == configs[0].head_dim for config in configs)
        assert all(config.num_heads == configs[0].num_heads for config in configs)
        assert all(config.num_kv_heads == configs[0].num_kv_heads for config in configs)
        self.configs = configs
        self.layer_idx = layer_idx
        q_einsums = []
        kv_einsums = []
        for config in configs:
            if config.lora_configs.get("attn") is not None:
                q_einsums.append(lora.Einsum(
                    shape=(config.num_heads, config.width, config.head_dim),
                    eqn="BTD,NDH->BTNH",
                    init_fn=jax.nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                    config=config.lora_configs.get("attn"),
                ))
                kv_einsums.append(lora.Einsum(
                    shape=(2, config.num_kv_heads, config.width, config.head_dim),
                    eqn="BTD,2NDH->2BTNH",
                    init_fn=jax.nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                    config=config.lora_configs.get("attn"),
                ))
            else:
                q_einsums.append(Einsum(
                    shape=(config.num_heads, config.width, config.head_dim),
                    eqn="BTD,NDH->BTNH",
                    init_fn=jax.nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                ))
                kv_einsums.append(Einsum(
                    shape=(2, config.num_kv_heads, config.width, config.head_dim),
                    eqn="BTD,2NDH->2BTNH",
                    init_fn=jax.nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                ))
        self.q_einsum = q_einsums.pop(0)
        self.kv_einsum = kv_einsums.pop(0)
        self.expert_q_einsums = q_einsums
        self.expert_kv_einsums = kv_einsums
    
        attn_vec_einsums = []
        for config in configs:
            if config.lora_configs.get("attn") is not None:
                attn_vec_einsums.append(lora.Einsum(
                    shape=(config.num_heads, config.head_dim, config.width),
                    eqn="BTNH,NHD->BTD",
                    init_fn=jax.nn.initializers.lecun_normal(in_axis=(-3, -2), out_axis=-1),
                    config=config.lora_configs.get("attn"),
                ))
            else:
                attn_vec_einsums.append(Einsum(
                    shape=(config.num_heads, config.head_dim, config.width),
                    eqn="BTNH,NHD->BTD",
                    init_fn=jax.nn.initializers.lecun_normal(in_axis=(-3, -2), out_axis=-1),
                ))
        self.attn_vec_einsum = attn_vec_einsums.pop(0)
        self.expert_attn_vec_einsums = attn_vec_einsums
        
        # Initialize QK normalization modules (always use RMS norm)
        self.q_norm = RMSNorm(configs[0].head_dim)
        self.k_norm = RMSNorm(configs[0].head_dim)
        
    def __call__(self, xs, positions, attn_mask, kv_cache):
        cfg = self.configs[0]  # Use first config for attention parameters
        dtype = next(x.dtype for x in xs if x is not None)
        qkvs = []
        q_einsums = [self.q_einsum, *self.expert_q_einsums]
        kv_einsums = [self.kv_einsum, *self.expert_kv_einsums]
        for x, q_einsum, kv_einsum in zip(xs, q_einsums, kv_einsums, strict=True):
            if x is None:
                continue
            q = q_einsum(x)
            k, v = kv_einsum(x)
            qkvs.append((q, k, v))
            
        q, k, v = (jnp.concatenate(y, axis=1) for y in zip(*qkvs, strict=True))
        
        # QK normalization (always applied)
        q = self.q_norm(q)
        k = self.k_norm(k)
        
        # Determine attention type and base frequency based on layer_idx
        attn_type = cfg.layer_attention_types[self.layer_idx]
        
        if attn_type == AttentionType.LOCAL_SLIDING:
            base_frequency = cfg.local_base_frequency
        else:  # GLOBAL
            base_frequency = cfg.global_base_frequency
        
        # RoPE with layer-specific base frequency
        q = _apply_rope(q, positions=positions, base_frequency=base_frequency, rope_scale_factor=cfg.rope_scale_factor)
        k = _apply_rope(k, positions=positions, base_frequency=base_frequency, rope_scale_factor=cfg.rope_scale_factor)
        
        # Scaling
        if cfg.query_pre_attn_norm == QueryPreAttnNorm.BY_HEAD_DIM:
            q = q * (cfg.head_dim ** -0.5)
        elif cfg.query_pre_attn_norm == QueryPreAttnNorm.BY_EMBED_OVER_HEADS:
            q = q * ((cfg.embed_dim // cfg.num_heads) ** -0.5)
        else: 
            raise ValueError(f"Invalid query pre-attention norm: {cfg.query_pre_attn_norm}")
        
        # Cache handling
        if kv_cache is not None:
            cache_k, cache_v = kv_cache[:2]
            k = jnp.concatenate([cache_k, k], axis=1)
            v = jnp.concatenate([cache_v, v], axis=1)
        
        # Attention logits
        group_size = cfg.num_heads // cfg.num_kv_heads
        q = einops.rearrange(q, "b t (k g) h -> b t k g h", k=cfg.num_kv_heads, g=group_size)
        logits = einops.einsum(q, k, "b t k g h, b s k h -> b k g t s")
        
        # Soft-cap on logits
        if cfg.attn_logits_soft_cap is not None:
            logits = jnp.tanh(logits / cfg.attn_logits_soft_cap) * cfg.attn_logits_soft_cap
        
        # Sliding mask
        if attn_type == AttentionType.LOCAL_SLIDING:
            sliding_mask = _create_sliding_mask(positions, cfg.sliding_window_size)
            attn_mask = attn_mask & sliding_mask
        
        masked_logits = jnp.where(attn_mask[:, :, None, :], logits, BIG_NEG)
        probs = jax.nn.softmax(masked_logits, axis=-1).astype(dtype)
        encoded = einops.einsum(probs, v, "b k g t s, b s k h -> b t k g h")
        encoded = einops.rearrange(encoded, "b t k g h -> b t (k g) h")
        
        out = []
        start = 0
        attn_vec_einsums = [self.attn_vec_einsum, *self.expert_attn_vec_einsums]
        for x, attn_vec_einsum in zip(xs, attn_vec_einsums, strict=True):
            if x is not None:
                end = start + x.shape[1]
                out.append(attn_vec_einsum(encoded[:, start:end]))
                start = end
            else:
                out.append(None)
        return out, (k, v)