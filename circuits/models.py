"""Model loading and weight access for attention-only TransformerLens checkpoints.

TransformerLens convention (HookedTransformer):
    W_E   : [d_vocab, d_model]
    W_U   : [d_model, d_vocab]
    W_Q   : [n_layers, n_heads, d_model, d_head]
    W_K   : [n_layers, n_heads, d_model, d_head]
    W_V   : [n_layers, n_heads, d_model, d_head]
    W_O   : [n_layers, n_heads, d_head,  d_model]

A token embedding e (shape [d_model]) passes through head h as
    v = e @ W_V[h]      -> [d_head]
    o = v @ W_O[h]      -> [d_model]
and the per-token logit contribution is o @ W_U -> [d_vocab].
"""
from __future__ import annotations

import os
from functools import lru_cache

import torch

# Cache HF / TransformerLens downloads on the project filesystem to avoid
# wiping them on home-dir cleanups.
_CACHE = os.environ.get(
    "TRANSFORMER_CIRCUITS_CACHE",
    "/sensei-fs/users/janmenjayap/paper-pe-charcha/transformer-circuits/.cache",
)
os.makedirs(_CACHE, exist_ok=True)
os.environ.setdefault("HF_HOME", _CACHE)
os.environ.setdefault("TRANSFORMERS_CACHE", _CACHE)
os.environ.setdefault("HF_DATASETS_CACHE", _CACHE)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@lru_cache(maxsize=None)
def load(name: str):
    """Load a TransformerLens HookedTransformer by short name.

    Valid names: 'attn-only-1l', 'attn-only-2l', 'attn-only-3l', 'attn-only-4l'.
    """
    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained(name)
    model.to(device())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
