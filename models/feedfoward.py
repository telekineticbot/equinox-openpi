import jax
import jax.numpy as jnp
import equinox

class FeedForward(equinox.Module):
    gating_einsum: jax.Array = equinox.field(static=False)
    linear: jax.Array = equinox.field(static=False)
    transpose_gating_einsum: bool = equinox.field(static=True, default=False)
    
    def __init__(self, features: int, hidden_dim: int, transpose_gating_einsum: bool = False, rng: jax.Array = jax.random.PRNGKey(0)):
        self.transpose_gating_einsum = transpose_gating_einsum
        rng, key = jax.random.split(rng)
        
        if transpose_gating_einsum:
            # Gemma-3 style: weight shape (hidden_dim, features)
            self.gating_einsum = jax.nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,))(
                key,
                (2, hidden_dim, features),
            )
        else:
            # Gemma-1/2 style: weight shape (features, hidden_dim)
            self.gating_einsum = jax.nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,))(
                key,
                (2, features, hidden_dim),
            )
        rng, key = jax.random.split(rng)
        self.linear = jax.nn.initializers.lecun_normal(in_axis=-2, out_axis=-1)(
            key,
            (hidden_dim, features),
        )
    
    def __call__(self, x: jax.Array):
        dtype = x.dtype
        if self.transpose_gating_einsum:
            # Gemma-3 style: x @ W^T
            ff_gate = jnp.dot(x, self.gating_einsum[0].T.astype(x.dtype))
            gate_value = jax.nn.gelu(ff_gate)
            ff1 = jnp.dot(x, self.gating_einsum[1].T.astype(x.dtype))
        else:
            # Gemma-1/2 style: x @ W
            ff_gate = jnp.dot(x, self.gating_einsum[0].astype(x.dtype))
            gate_value = jax.nn.gelu(ff_gate)
            ff1 = jnp.dot(x, self.gating_einsum[1].astype(x.dtype))
        
        activations = gate_value * ff1
        outputs = jnp.dot(activations, self.linear.astype(x.dtype))
        assert outputs.dtype == dtype
        return outputs