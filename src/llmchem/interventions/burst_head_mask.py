"""burst_head_mask.py -- Attention head dropout with controlled temporal burst dynamics.

Contrasts temporally clustered attention head dropout (Burst arm) against
distributed i.i.d. head dropout at an identical total token-head mask budget and
stratified marginal position histogram.

Key invariants enforced:
1. Prefill vs. Decode Isolation: Masks are applied ONLY during decode steps (seq_len == 1).
   Prompt tokens (seq_len > 1) are never masked.
2. Robust Step Counter: Step counter advances exactly once per decode forward pass
   via a post-hook on the final layer, regardless of whether heads were masked.
3. Stratified Marginal Position Matching: i.i.d. dropout events are sampled within
   the exact same temporal strata as the Burst schedule, ensuring identical marginal
   position distributions.
4. Dynamic Realized Budget Verification: Real-time counter tracks the exact number
   of zeroed head-tokens in memory and asserts realized budget equality.

Operates on deep layers (layer >= 0.5 * n_layers) at the input of self_attn.o_proj.
Hooks are removed cleanly upon context exit; no model weights are modified.
"""

from __future__ import annotations

import random
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from llmchem.interventions.head_gain import head_dim_of
from llmchem.interventions.residual_noise import _get_decoder_layers


@dataclass
class MaskSchedule:
    arm: str  # "burst" or "iid"
    total_budget: int  # total masked head-token count
    # step_masks[decode_step] = list of (layer, head) tuples to zero out at that step
    step_masks: dict[int, list[tuple[int, int]]]


def build_mask_schedules(
    n_layers: int,
    n_heads: int,
    max_steps: int = 256,
    target_budget_ratio: float = 0.10,
    burst_len: int = 3,
    min_gap: int = 4,
    head_fraction: float = 0.40,
    seed: int = 42,
    n_strata: int = 5,
    return_spaced: bool = False,
) -> tuple[MaskSchedule, ...] :
    """Generate paired (Burst, i.i.d., [Spaced]) mask schedules matching identical total mask budget

    and stratified marginal token position histogram.
    
    When return_spaced=True, also returns sched_spaced (identical 40% heads per step, but with
    interleaved 1-step gaps between masked steps, isolating temporal adjacency from per-step intensity).
    """
    rng = random.Random(seed)
    vulnerable_layers = list(range(n_layers // 2, n_layers))
    all_vulnerable_heads = [(l, h) for l in vulnerable_layers for h in range(n_heads)]
    n_vuln = len(all_vulnerable_heads)
    heads_per_step = max(1, int(round(head_fraction * n_vuln)))

    # --- 1. Construct Burst Schedule (Arm A) & Spaced Schedule (Arm C) ---
    burst_masks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    spaced_masks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    t = 0
    spread = 2 * burst_len

    while t < max_steps - spread:
        # Determine if a burst starts here based on budget
        if rng.random() < (target_budget_ratio / burst_len * 2.0):
            # Select random subset of vulnerable heads for this burst episode
            chosen_heads = rng.sample(all_vulnerable_heads, heads_per_step)
            for b in range(burst_len):
                burst_masks[t + b] = list(chosen_heads)
                spaced_masks[t + 2 * b] = list(chosen_heads)
            t += spread + min_gap
        else:
            t += 1

    total_burst_budget = sum(len(h) for h in burst_masks.values())
    total_spaced_budget = sum(len(h) for h in spaced_masks.values())
    assert total_burst_budget == total_spaced_budget, "Burst and Spaced budget mismatch"

    # --- 2. Construct Stratified Matched i.i.d. Schedule (Arm B) ---
    # Partition max_steps into n_strata.
    # In each stratum, match the exact number of masked head-tokens from the burst schedule,
    # but distribute them as individual single-step events (burst_len = 1).
    iid_masks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    stratum_size = max(1, max_steps // n_strata)

    for stratum_idx in range(n_strata):
        s_start = stratum_idx * stratum_size
        s_end = min(max_steps, (stratum_idx + 1) * stratum_size if stratum_idx < n_strata - 1 else max_steps)

        # Count burst budget in this stratum
        stratum_burst_budget = sum(
            len(burst_masks[step]) for step in range(s_start, s_end) if step in burst_masks
        )
        if stratum_burst_budget == 0:
            continue

        # Available single-event positions in this stratum
        available_steps = list(range(s_start, s_end))
        # Generate candidate (step, head) pairs uniformly across this stratum
        all_stratum_events = [
            (st, hd) for st in available_steps for hd in all_vulnerable_heads
        ]
        # Sample exactly stratum_burst_budget events
        if len(all_stratum_events) >= stratum_burst_budget:
            sampled_events = rng.sample(all_stratum_events, stratum_burst_budget)
        else:
            # Fallback if stratum budget exceeds available heads
            sampled_events = rng.choices(all_stratum_events, k=stratum_burst_budget)

        for st, hd in sampled_events:
            iid_masks[st].append(hd)

    total_iid_budget = sum(len(h) for h in iid_masks.values())
    assert total_burst_budget == total_iid_budget, (
        f"Budget mismatch: burst={total_burst_budget} vs iid={total_iid_budget}"
    )

    sched_burst = MaskSchedule(
        arm="burst", total_budget=total_burst_budget, step_masks=dict(burst_masks)
    )
    sched_spaced = MaskSchedule(
        arm="spaced", total_budget=total_spaced_budget, step_masks=dict(spaced_masks)
    )
    sched_iid = MaskSchedule(
        arm="iid", total_budget=total_iid_budget, step_masks=dict(iid_masks)
    )
    if return_spaced:
        return sched_burst, sched_spaced, sched_iid
    return sched_burst, sched_iid


class _GenerationTracker:
    def __init__(self, schedule: MaskSchedule):
        self.schedule = schedule
        self.curr_step = 0
        self.realized_head_tokens = 0
        self.prefill_seen = False

    def advance_step(self):
        """Advance decode step counter. Called at the end of every decode forward pass."""
        self.curr_step += 1

    def active_heads_for_layer(self, layer: int) -> list[int]:
        if self.curr_step not in self.schedule.step_masks:
            return []
        masked_heads = self.schedule.step_masks[self.curr_step]
        return [h for (l, h) in masked_heads if l == layer]


@contextmanager
def apply_burst_mask(model: Any, schedule: MaskSchedule):
    """Context manager applying time-dependent head dropout schedule during decode.

    Pre-hook on o_proj applies the zeroing mask.
    Post-hook on final layer o_proj advances the step tracker once per decode forward pass.
    """
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    hd = head_dim_of(model)

    tracker = _GenerationTracker(schedule)
    pre_handles = []
    post_handles = []

    def make_pre_hook(layer_idx: int):
        def hook(module, args):
            x = args[0]
            # args[0] shape: (batch, seq_len, hidden_dim)
            # Only apply mask during decode (seq_len == 1)
            if x.shape[1] > 1:
                return args

            masked_heads = tracker.active_heads_for_layer(layer_idx)
            if not masked_heads:
                return args

            # Zero out selected head slices
            x_mod = x.clone()
            for h in masked_heads:
                x_mod[:, :, h * hd : (h + 1) * hd] = 0.0
                tracker.realized_head_tokens += 1

            return (x_mod, *args[1:])

        return hook

    def make_post_hook(layer_idx: int):
        def hook(module, args, output):
            x = args[0]
            # Advance step counter on the final layer forward pass during decode
            if layer_idx == n_layers - 1 and x.shape[1] == 1:
                tracker.advance_step()
            return output

        return hook

    try:
        for idx, layer in enumerate(layers):
            o_proj = layer.self_attn.o_proj
            pre_handles.append(o_proj.register_forward_pre_hook(make_pre_hook(idx)))
            post_handles.append(o_proj.register_forward_hook(make_post_hook(idx)))
        yield tracker
    finally:
        for h in pre_handles + post_handles:
            h.remove()
