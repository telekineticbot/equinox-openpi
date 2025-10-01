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
    query_pre_attn_norm: QueryPreAttnNorm = equinox.field(static=True, default=QueryPreAttnNorm.BY_HEAD_DIM)
    attn_type: AttentionType = equinox.field(static=True, default=AttentionType.GLOBAL)
    sliding_window_size: Optional[int] = equinox.field(static=True, default=None)
    attn_logits_soft_cap: Optional[float] = equinox.field(static=True, default=None)
    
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
            )
        raise ValueError(f"Unknown variant: {variant}")