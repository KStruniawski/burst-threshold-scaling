"""Gaussian noise injected into the residual stream at one decoder layer —
the computational-route intervention this pilot contrasts against the
semantic-route persona prompt (see `persona_prompt.py`).

`dose` is sigma expressed as a fraction of that token's OWN hidden-state RMS
norm at the hook point, not an absolute magnitude — this keeps a dose
comparable across model sizes/layers/precisions, since raw activation scale
varies a lot across those. `dose=0.0` is a true no-op: no hook is installed,
so it's a legitimate zero-overhead baseline condition, not "noise with sigma
0" (which would still cost a hook call).

Neuro rationale (see Ideas and notes/intervention module §3): stochastic
resonance / residual-stream noise-induced membrane excitability noise — a content-free
perturbation of the computation itself, as opposed to the persona route's
purely narrative alteration.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch


def _get_decoder_layers(model):
    """Locate the ModuleList of decoder layers. Covers Llama/Qwen-style
    architectures (`model.model.layers`), which is what Qwen3 and most
    current open decoder-only models use. Extend this if a new architecture
    needs a different path."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers  # Pythia / GPT-NeoX (paper p17)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h  # GPT-2-style, kept for test models
    raise AttributeError(
        "Could not find decoder layers on this model (expected "
        "model.model.layers, as in Llama/Qwen-style architectures). "
        "Add a case to residual_noise._get_decoder_layers()."
    )


@contextmanager
def apply(model, *, dose: float, layer_fraction: float = 0.5):
    """Install (for the duration of the `with` block) a forward hook on one
    decoder layer that adds `dose * per_token_rms` Gaussian noise to its
    output hidden states.

    `layer_fraction` selects the layer as a fraction of total depth (0.5 =
    middle layer) rather than an absolute index, so the same config value
    works across models with different depths.
    """
    if dose == 0.0:
        yield
        return

    layers = _get_decoder_layers(model)
    layer_idx = min(int(layer_fraction * (len(layers) - 1)), len(layers) - 1)
    target = layers[layer_idx]

    def _hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        rms = hidden.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(hidden.dtype)
        noise = torch.randn_like(hidden) * rms * dose
        noised = hidden + noise
        if isinstance(output, tuple):
            return (noised, *output[1:])
        return noised

    handle = target.register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()
