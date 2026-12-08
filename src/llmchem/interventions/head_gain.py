"""A gain on the contribution of chosen attention heads (head-gain intervention, head-gain utilities, protocol p13.A1).

The attention output of every head is concatenated before the output projection. Multiplying the
slice that belongs to a head, at the input of `o_proj`, by `gain` scales exactly that head's
contribution to the residual stream at every position, whatever the attention implementation
(eager, SDPA or flash). `gain` 0 removes the heads, 1 leaves the model untouched, above 1 boosts
them. The chosen heads come from a scoring pass (`analysis/retrieval_heads.py`), so the runner uses
this module directly and it is not in `registry.py`.

Works for the Llama, Qwen and Gemma decoder layouts used in this project (`self_attn.o_proj`). The
hooks are removed on exit; no weight is touched.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from contextlib import contextmanager

from llmchem.interventions.residual_noise import _get_decoder_layers


def head_dim_of(model) -> int:
    cfg = model.config
    return int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)


def n_heads_of(model) -> int:
    return int(model.config.num_attention_heads)


@contextmanager
def apply(model, *, heads: Iterable[tuple[int, int]], gain: float):
    """Scale the contribution of `heads` ((layer, head) pairs) by `gain` inside the `with` block."""
    by_layer: dict[int, list[int]] = defaultdict(list)
    n_layers = len(_get_decoder_layers(model))
    for layer, head in heads:
        if not (0 <= layer < n_layers and 0 <= head < n_heads_of(model)):
            raise ValueError(f"head ({layer}, {head}) does not exist in this model")
        by_layer[layer].append(head)
    if gain == 1.0 or not by_layer:
        yield
        return
    hd = head_dim_of(model)
    handles = []

    def make_hook(chosen: list[int]):
        def hook(module, args):
            x = args[0].clone()
            for h in chosen:
                x[..., h * hd : (h + 1) * hd] *= gain
            return (x, *args[1:])

        return hook

    layers = _get_decoder_layers(model)
    try:
        for layer, chosen in by_layer.items():
            o_proj = layers[layer].self_attn.o_proj
            handles.append(o_proj.register_forward_pre_hook(make_hook(sorted(set(chosen)))))
        yield
    finally:
        for handle in handles:
            handle.remove()
