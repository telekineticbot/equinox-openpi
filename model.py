from typing import List
import urllib.request
import pathlib
from PIL import Image

import jax
import jax.numpy as jnp
import jaxtyping
import equinox
import numpy as np
import flax
import einops

import models.siglip as siglip
import models.gemma as gemma
from tokenizer import Tokenizer

def load_paligemma():
    model_path = pathlib.Path("pt_224.npz")
    if not model_path.exists():
        with urllib.request.urlopen("https://storage.googleapis.com/vertex-model-garden-paligemma-us/paligemma/pt_224.npz") as f:
            with open(model_path, "wb") as out:
                out.write(f.read())
    with open(model_path, "rb") as f:
        model_params = dict(np.load(f, allow_pickle=True))
    params = flax.traverse_util.unflatten_dict(model_params, sep="/")["params"]
    img_params = params["img"]
    llm_params = params["llm"]
    
    siglip_model = siglip.load(img_params)
    gemma_model = gemma.load(llm_params)
    
    return siglip_model, gemma_model    

def generate_attn_mask(context_timesteps: jax.Array, latent_timesteps: jax.Array) -> jax.Array:
    """
    Generates a casual mask using timesteps for each token. This allows you to have out of order tokens. We can either be encoding things into the latent or decoding things into the context
    token_timesteps: array of unsigned integers with shape (T1,)
    latent_timesteps: array of unsigned integers with shape (T2,)
    output: array of bools equal with shape (T2, T1)
    """
    return einops.repeat(latent_timesteps, "t1 -> t1 t2", t2=context_timesteps.shape[0]) >= einops.repeat(context_timesteps, "t1 -> t1 t2", t2=latent_timesteps.shape[0]).T
