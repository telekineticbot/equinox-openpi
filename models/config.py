from typing import Sequence, TypeAlias, List, Optional
from typing_extensions import Self
from enum import Enum

import jax
import jax.numpy as jnp
import jaxtyping
import equinox 

import models.lora as lora

class AttentionType(Enum):
    GLOBAL = "global"
    LOCAL_SLIDING = "local_sliding"


class QueryPreAttnNorm(Enum):
    BY_HEAD_DIM = "by_head_dim"
    BY_EMBED_OVER_HEADS = "by_embed_over_heads"

class Config(equinox.Module):
    width: int = equinox.field(static=True)
    depth: int = equinox.field(static=True)
    mlp_dim: int = equinox.field(static=True)
    num_heads: int = equinox.field(static=True)
    num_kv_heads: int = equinox.field(static=True)
    head_dim: int = equinox.field(static=True)
    lora_configs: dict[str, lora.Config] = equinox.field(static=True)
    layer_attention_types: Sequence[AttentionType] = equinox.field(static=True)
    query_pre_attn_norm: QueryPreAttnNorm = equinox.field(static=True, default=QueryPreAttnNorm.BY_HEAD_DIM)
    sliding_window_size: Optional[int] = equinox.field(static=True, default=None)
    attn_logits_soft_cap: Optional[float] = equinox.field(static=True, default=None)
    
    # Gemma-3 specific options
    use_post_attn_norm: bool = equinox.field(static=True, default=False)
    use_post_ffw_norm: bool = equinox.field(static=True, default=False)
    transpose_gating_einsum: bool = equinox.field(static=True, default=False)
    final_logit_softcap: Optional[float] = equinox.field(static=True, default=None)
    local_base_frequency: float = equinox.field(static=True, default=10_000.0)
    global_base_frequency: float = equinox.field(static=True, default=1_000_000.0)
    rope_scale_factor: float = equinox.field(static=True, default=1.0)
    
    @classmethod
    def make_attention_layer_types(cls, pattern, num_layers):
        """Create a list of attention types for the specified number of layers by repeating the pattern."""
        return (pattern * ((num_layers // len(pattern)) + 1))[:num_layers]
    
    @classmethod
    def get_variant(cls, variant: str) -> Self:
        """Returns config for specified gemma variant."""
        if variant == "dummy":
            return Config(
                width=64,
                depth=4,
                mlp_dim=128,
                num_heads=8,
                num_kv_heads=1,
                head_dim=16,
                lora_configs={},
                query_pre_attn_norm=QueryPreAttnNorm.BY_HEAD_DIM,
                sliding_window_size=None,
                attn_logits_soft_cap=None,
                use_post_attn_norm=False,
                use_post_ffw_norm=False,
                transpose_gating_einsum=False,
                final_logit_softcap=None,
                local_base_frequency=10_000.0,
                global_base_frequency=1_000_000.0,
                rope_scale_factor=1.0,
                layer_attention_types=cls.make_attention_layer_types([AttentionType.GLOBAL], 4),
            )
        if variant == "gemma_300m":
            # 311M params
            return Config(
                width=1024,
                depth=18,
                mlp_dim=4096,
                num_heads=8,
                num_kv_heads=1,
                head_dim=256,
                lora_configs={},
                query_pre_attn_norm=QueryPreAttnNorm.BY_HEAD_DIM,
                sliding_window_size=None,
                attn_logits_soft_cap=None,
                use_post_attn_norm=False,
                use_post_ffw_norm=False,
                transpose_gating_einsum=False,
                final_logit_softcap=None,
                local_base_frequency=10_000.0,
                global_base_frequency=1_000_000.0,
                rope_scale_factor=1.0,
                layer_attention_types=cls.make_attention_layer_types([AttentionType.GLOBAL], 18),
            )
        if variant == "gemma_2b":
            return Config(
                width=2048,
                depth=18,
                mlp_dim=16_384,
                num_heads=8,
                num_kv_heads=1,
                head_dim=256,
                lora_configs={},
                query_pre_attn_norm=QueryPreAttnNorm.BY_HEAD_DIM,
                sliding_window_size=None,
                attn_logits_soft_cap=None,
                use_post_attn_norm=False,
                use_post_ffw_norm=False,
                transpose_gating_einsum=False,
                final_logit_softcap=None,
                local_base_frequency=10_000.0,
                global_base_frequency=1_000_000.0,
                rope_scale_factor=1.0,
                layer_attention_types=cls.make_attention_layer_types([AttentionType.GLOBAL], 18),
            )
        if variant == "gemma_2b_lora":
            return Config(
                width=2048,
                depth=18,
                mlp_dim=16_384,
                num_heads=8,
                num_kv_heads=1,
                head_dim=256,
                lora_configs={"attn": lora.LoRAConfig(rank=16, alpha=16.0), "ffn": lora.LoRAConfig(rank=16, alpha=16.0)},
                query_pre_attn_norm=QueryPreAttnNorm.BY_HEAD_DIM,
                sliding_window_size=None,
                attn_logits_soft_cap=None,
                use_post_attn_norm=False,
                use_post_ffw_norm=False,
                transpose_gating_einsum=False,
                final_logit_softcap=None,
                local_base_frequency=10_000.0,
                global_base_frequency=1_000_000.0,
                rope_scale_factor=1.0,
                layer_attention_types=cls.make_attention_layer_types([AttentionType.GLOBAL], 18),
            )
        if variant == "gemma_300m_lora":
            # 311M params
            return Config(
                width=1024,
                depth=18,
                mlp_dim=4096,
                num_heads=8,
                num_kv_heads=1,
                head_dim=256,
                lora_configs={"attn": lora.LoRAConfig(rank=32, alpha=32.0), "ffn": lora.LoRAConfig(rank=32, alpha=32.0)},
                query_pre_attn_norm=QueryPreAttnNorm.BY_HEAD_DIM,
                sliding_window_size=None,
                attn_logits_soft_cap=None,
                use_post_attn_norm=False,
                use_post_ffw_norm=False,
                transpose_gating_einsum=False,
                final_logit_softcap=None,
                local_base_frequency=10_000.0,
                global_base_frequency=1_000_000.0,
                rope_scale_factor=1.0,
                layer_attention_types=cls.make_attention_layer_types([AttentionType.GLOBAL], 18),
            )
        if variant == "gemma3_270m":
            # Gemma-3 270M configuration
            GEMMA3_ATTENTION_PATTERN = [AttentionType.LOCAL_SLIDING] * 5 + [AttentionType.GLOBAL]
            _NUM_LAYERS_GEMMA3_270M = 18
            
            return Config(
                width=640,  # embed_dim
                depth=18,
                mlp_dim=2048,  # hidden_dim = embed_dim * 8 // 2
                num_heads=4,
                num_kv_heads=1,
                head_dim=256,
                lora_configs={},
                sliding_window_size=512,
                use_post_attn_norm=True,
                use_post_ffw_norm=True,
                transpose_gating_einsum=True,
                query_pre_attn_norm=QueryPreAttnNorm.BY_HEAD_DIM,
                attn_logits_soft_cap=None,
                final_logit_softcap=None,
                local_base_frequency=10_000.0,
                global_base_frequency=1_000_000.0,
                rope_scale_factor=1.0,
                layer_attention_types=cls.make_attention_layer_types(
                    GEMMA3_ATTENTION_PATTERN, 
                    _NUM_LAYERS_GEMMA3_270M
                ),
            )
        raise ValueError(f"Unknown variant: {variant}")