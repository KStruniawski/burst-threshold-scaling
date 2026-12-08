#!/usr/bin/env python3
"""Threshold scaling runner: Burst-intensity sweep and incomplete-gamma threshold fitting.

Implements:
- RunManager integration (`runs/p27-threshold/<run_id>/`) with manifest & resume.
- Fixed decode-step window T_steps(task, c) via `_NaturalEosTracker` LogitsProcessor:
  records first natural EOS step `tau_token`, suppresses EOS until `T_steps+1` tokens
  so all `T_steps` decode steps execute, and scores ONLY tokens before `tau_token`.
- Paired `iid_matched_eta_*` control for every (model, task, c, item, k, eta).
- Exact realized head-token budget invariant (pair_delta_realized == 0) & clean step check.
- Stage validation (`pilot`: N>=40, K>=3; `confirmatory`: N>=100, K=5; no overrides).
- Primary alpha=1 surface fit + stratified cluster bootstrap + strict RFC-8259 JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from llmchem.analysis.gamma_threshold_fit import (
    fit_gamma_surface,
    leave_one_level_out_predictive_check,
    stratified_surface_bootstrap,
)
from llmchem.benchmarks.algorithmic_tasks import (
    DEFAULT_LEVELS,
    AlgorithmicTask,
    generate_dataset,
    task_window_tokens,
    verify_task_detailed,
)
from llmchem.interventions.burst_head_mask import MaskSchedule, apply_burst_mask
from llmchem.models.hf import load_model, loaded_models
from llmchem.models.registry import load_model_config
from llmchem.utils.run_manager import RunManager

DEFAULT_ETAS = (0.10, 0.20, 0.30, 0.40, 0.50)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def derive_schedule_seed(
    base_seed: int,
    task_type: str,
    level: int,
    item_idx: int,
    k_idx: int,
    eta: float,
) -> int:
    """Derive a deterministic 32-bit schedule seed from full experimental coordinates."""
    key = f"{base_seed}:{task_type}:{level}:{item_idx}:{k_idx}:{eta:.4f}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:4], "big")


def schedule_checksum(schedule: MaskSchedule) -> str:
    """Compute a short deterministic SHA-256 checksum of a MaskSchedule."""
    canonical = [
        [int(step), sorted((int(l), int(h)) for (l, h) in heads)]
        for step, heads in sorted(schedule.step_masks.items())
    ]
    payload = json.dumps({"arm": schedule.arm, "masks": canonical}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_p27_schedules(
    n_layers: int,
    n_heads: int,
    max_steps: int = 256,
    target_budget_ratio: float = 0.04,
    burst_len: int = 3,
    min_gap: int = 2,
    head_fraction: float = 0.40,
    seed: int = 42,
    n_strata: int = 5,
) -> tuple[MaskSchedule, MaskSchedule]:
    """Build exact-budget-matched (burst, iid_matched) schedules for intensity eta."""
    if not (0.0 < head_fraction <= 1.0):
        raise ValueError(f"head_fraction must be in (0, 1], got {head_fraction}")
    if not (0.0 <= target_budget_ratio <= 1.0):
        raise ValueError(f"target_budget_ratio must be in [0, 1], got {target_budget_ratio}")

    rng = random.Random(seed)
    vulnerable_layers = list(range(n_layers // 2, n_layers))
    all_vulnerable_heads = [(l, h) for l in vulnerable_layers for h in range(n_heads)]
    n_vuln = len(all_vulnerable_heads)
    if n_vuln == 0:
        raise ValueError(f"No vulnerable layers for n_layers={n_layers}")

    target_total = int(round(target_budget_ratio * max_steps * n_vuln))
    heads_per_step = max(1, int(round(head_fraction * n_vuln)))

    # --- 1. Construct exact-budget Burst schedule ---
    burst_masks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    remaining = target_total

    for gap in (min_gap, 1, 0):
        if remaining == 0:
            break
        burst_masks.clear()
        remaining = target_total
        step_stride = burst_len + gap
        candidate_starts = list(range(0, max_steps - burst_len + 1, step_stride))
        rng.shuffle(candidate_starts)

        for start in candidate_starts:
            if remaining <= 0:
                break
            chosen_heads = rng.sample(all_vulnerable_heads, heads_per_step)
            for b in range(burst_len):
                if remaining <= 0:
                    break
                take = min(len(chosen_heads), remaining)
                burst_masks[start + b] = list(chosen_heads[:take])
                remaining -= take

    if remaining > 0:
        for step in range(max_steps):
            if remaining <= 0:
                break
            already = set(burst_masks.get(step, []))
            avail = [h for h in all_vulnerable_heads if h not in already]
            if not avail:
                continue
            take = min(len(avail), remaining)
            burst_masks[step].extend(rng.sample(avail, take))
            remaining -= take

    total_burst = sum(len(v) for v in burst_masks.values())
    assert total_burst == target_total, f"Burst budget {total_burst} != target {target_total}"

    # --- 2. Construct stratified matched random control schedule ---
    iid_masks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    stratum_size = max(1, max_steps // n_strata)
    for stratum_idx in range(n_strata):
        s_start = stratum_idx * stratum_size
        s_end = (
            min(max_steps, (stratum_idx + 1) * stratum_size)
            if stratum_idx < n_strata - 1
            else max_steps
        )
        stratum_budget = sum(len(burst_masks.get(st, [])) for st in range(s_start, s_end))
        if stratum_budget == 0:
            continue
        stratum_events = [(st, hd) for st in range(s_start, s_end) for hd in all_vulnerable_heads]
        if len(stratum_events) >= stratum_budget:
            sampled = rng.sample(stratum_events, stratum_budget)
        else:
            sampled = rng.choices(stratum_events, k=stratum_budget)
        for st, hd in sampled:
            iid_masks[st].append(hd)

    total_iid = sum(len(v) for v in iid_masks.values())
    assert total_iid == total_burst, f"Budget mismatch: burst={total_burst} vs iid={total_iid}"

    return (
        MaskSchedule(arm="burst", total_budget=total_burst, step_masks=dict(burst_masks)),
        MaskSchedule(arm="iid_matched", total_budget=total_iid, step_masks=dict(iid_masks)),
    )


class _NaturalEosTracker(LogitsProcessor):
    """Record first natural EOS greedy step tau_token, optionally suppressing EOS for full window."""

    def __init__(self, eos_ids: set[int], window_steps: int, suppress_eos: bool = True) -> None:
        self.eos_ids = eos_ids
        self.window_steps = window_steps
        self.suppress_eos = suppress_eos
        self.step_idx = 0
        self.first_eos_step: int | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.eos_ids and self.first_eos_step is None:
            top_tok = int(torch.argmax(scores[0]).item())
            if top_tok in self.eos_ids:
                self.first_eos_step = self.step_idx
        if self.suppress_eos and self.eos_ids and self.step_idx < self.window_steps:
            for eid in self.eos_ids:
                if 0 <= eid < scores.shape[-1]:
                    scores[:, eid] = -float("inf")
        self.step_idx += 1
        return scores


def _collect_eos_ids(model: Any, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            ids.update(int(x) for x in src)
    return ids


def _format_prompt(tokenizer: Any, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    return prompt


def _generate_fixed_window(
    model: Any,
    tokenizer: Any,
    device: str,
    prompt: str,
    schedule: MaskSchedule,
    window_steps: int,
    early_stop_eos: bool = False,
) -> dict[str, Any]:
    """Generate up to window_steps+1 tokens, recording natural EOS step tau and scoring pre-tau text."""
    formatted = _format_prompt(tokenizer, prompt)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])
    target_new_tokens = window_steps + 1

    eos_ids = _collect_eos_ids(model, tokenizer)
    eos_tracker = _NaturalEosTracker(
        eos_ids=eos_ids, window_steps=window_steps, suppress_eos=not early_stop_eos
    )

    with apply_burst_mask(model, schedule) as tracker:
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=target_new_tokens,
                do_sample=False,
                logits_processor=LogitsProcessorList([eos_tracker]),
                pad_token_id=tokenizer.pad_token_id,
            )

    gen_ids = out_ids[0, prompt_len:]
    n_gen = int(gen_ids.shape[0])
    natural_eos_found = eos_tracker.first_eos_step is not None
    tau_token = int(eos_tracker.first_eos_step) if natural_eos_found else n_gen
    scored_ids = gen_ids[:tau_token]
    scored_text = tokenizer.decode(scored_ids, skip_special_tokens=True)

    # Token 0 comes from prefill; tokens 1..tau_token-1 correspond to decode steps 0..tau_token-2
    decode_steps_before_tau = max(0, tau_token - 1)
    realized_before_tau = sum(
        len(heads)
        for step, heads in schedule.step_masks.items()
        if step < decode_steps_before_tau
    )
    planned_up_to_hook = sum(
        len(heads)
        for step, heads in schedule.step_masks.items()
        if step < int(tracker.curr_step)
    )

    if n_gen == target_new_tokens:
        finish_reason = "window_complete"
    elif eos_ids and n_gen > 0 and int(gen_ids[-1].item()) in eos_ids:
        finish_reason = "eos"
    else:
        finish_reason = "truncated_other"

    return {
        "scored_text": scored_text,
        "n_generated_tokens": n_gen,
        "hook_steps": int(tracker.curr_step),
        "finish_reason": finish_reason,
        "realized_head_tokens": int(tracker.realized_head_tokens),
        "planned_up_to_hook": int(planned_up_to_hook),
        "tau_token": tau_token,
        "natural_eos_found": natural_eos_found,
        "realized_before_tau": int(realized_before_tau),
    }


def _infer_model_dims(model: Any) -> tuple[int, int]:
    cfg = model.config
    return int(cfg.num_hidden_layers), int(cfg.num_attention_heads)


def validate_stage_args(args: argparse.Namespace) -> None:
    """Enforce pre-registered N, K, etas, and non-override rules for pilot/confirmatory."""
    if len({f"{eta:.2f}" for eta in args.etas}) != len(args.etas):
        raise ValueError(f"Duplicate etas after 2-decimal key formatting: {args.etas}")
    if args.stage == "pilot":
        if args.n_items < 40 or args.k_seeds < 3:
            raise ValueError(
                f"Stage 'pilot' requires --n-items >= 40 and --k-seeds >= 3, "
                f"got n_items={args.n_items}, k_seeds={args.k_seeds}"
            )
    elif args.stage == "confirmatory":
        if args.n_items < 100 or args.k_seeds != 5:
            raise ValueError(
                f"Stage 'confirmatory' requires --n-items >= 100 and --k-seeds == 5, "
                f"got n_items={args.n_items}, k_seeds={args.k_seeds}"
            )
    if args.stage in ("pilot", "confirmatory"):
        if args.allow_budget_mismatch:
            raise ValueError(f"--allow-budget-mismatch is forbidden in stage {args.stage!r}.")
        if args.max_new_tokens is not None:
            raise ValueError(f"--max-new-tokens override is forbidden in stage {args.stage!r}.")


def _execute_sweep(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"

    existing_records: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, str, str, int]] = set()
    if args.resume_dir is not None and results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            existing_records.append(rec)
            completed_keys.add(
                (str(rec["task_type"]), str(rec["instance_id"]), str(rec["arm_key"]), int(rec["k_idx"]))
            )

    loaded = None
    model_commit: str | None = None
    if not args.dry_run:
        mcfg = load_model_config(args.model)
        loaded = load_model(
            hf_id=mcfg["hf_id"],
            dtype=mcfg.get("dtype", "bfloat16"),
            revision=mcfg.get("revision"),
        )
        n_layers, n_heads = _infer_model_dims(loaded.model)
        lm_list = loaded_models()
        model_commit = lm_list[-1].get("commit_hash") if lm_list else None
    else:
        n_layers, n_heads = 32, 32

    surface_summaries: dict[str, Any] = {}
    predictive_summaries: dict[str, Any] = {}
    diagnostics_by_task: dict[str, Any] = {}
    sensitivity_summaries: dict[str, Any] = {}
    bootstrap_summaries: dict[str, Any] = {}
    levels_by_task: dict[str, list[int]] = {}
    budget_violations = 0
    all_primary_converged = True
    all_ci_valid = True

    file_mode = "a" if (args.resume_dir is not None and results_path.exists()) else "w"
    with results_path.open(file_mode, encoding="utf-8") as fout:
        for task_type in args.tasks:
            levels = list(args.levels) if args.levels else list(DEFAULT_LEVELS[task_type])
            levels_by_task[task_type] = levels
            dataset: list[AlgorithmicTask] = generate_dataset(
                task_type=task_type,
                levels=levels,
                n_per_level=args.n_items,
                base_seed=args.base_seed,
            )

            counts: dict[str, dict[int, list[int]]] = defaultdict(
                lambda: defaultdict(lambda: [0, 0])
            )
            task_records: list[dict[str, Any]] = [
                r for r in existing_records if r["task_type"] == task_type
            ]
            for r in task_records:
                counts[str(r["arm_key"])][int(r["complexity"])][0] += int(r["correct"])
                counts[str(r["arm_key"])][int(r["complexity"])][1] += 1

            for item in dataset:
                window_steps = (
                    args.max_new_tokens
                    if args.max_new_tokens is not None
                    else task_window_tokens(task_type, item.level)
                )
                instance_id = f"{task_type}:L{item.level}:i{item.item_idx}"

                # 1. Clean baseline
                clean_key = (task_type, instance_id, "clean", 0)
                if clean_key not in completed_keys:
                    clean_sched = MaskSchedule(arm="clean", total_budget=0, step_masks={})
                    if args.dry_run:
                        gen_out = {
                            "scored_text": "ANSWER: 0",
                            "n_generated_tokens": window_steps + 1,
                            "hook_steps": window_steps,
                            "finish_reason": "dry_run",
                            "realized_head_tokens": 0,
                            "planned_up_to_hook": 0,
                            "tau_token": window_steps + 1,
                            "natural_eos_found": False,
                            "realized_before_tau": 0,
                        }
                    else:
                        assert loaded is not None
                        gen_out = _generate_fixed_window(
                            loaded.model,
                            loaded.tokenizer,
                            loaded.device,
                            item.prompt,
                            clean_sched,
                            window_steps,
                            early_stop_eos=args.early_stop_eos,
                        )
                    clean_expected_steps = (
                        max(0, gen_out["n_generated_tokens"] - 1)
                        if args.early_stop_eos
                        else window_steps
                    )
                    if gen_out["hook_steps"] != clean_expected_steps:
                        budget_violations += 1
                        if not args.allow_budget_mismatch:
                            raise RuntimeError(
                                f"Clean step invariant violated at {instance_id}: "
                                f"hook_steps={gen_out['hook_steps']} != {clean_expected_steps}"
                            )
                    v_clean = verify_task_detailed(item, gen_out["scored_text"])
                    clean_rec = {
                        "model": args.model,
                        "stage": args.stage,
                        "task_type": task_type,
                        "level": item.level,
                        "complexity": item.complexity,
                        "item_idx": item.item_idx,
                        "instance_id": instance_id,
                        "arm": "clean",
                        "arm_key": "clean",
                        "eta": 0.0,
                        "k_idx": 0,
                        "schedule_seed": 0,
                        "schedule_checksum": schedule_checksum(clean_sched),
                        "window_steps": window_steps,
                        "hook_steps": gen_out["hook_steps"],
                        "n_generated_tokens": gen_out["n_generated_tokens"],
                        "finish_reason": gen_out["finish_reason"],
                        "tau_token": gen_out["tau_token"],
                        "natural_eos_found": gen_out["natural_eos_found"],
                        "planned_budget": 0,
                        "realized_head_tokens": gen_out["realized_head_tokens"],
                        "realized_before_tau": gen_out["realized_before_tau"],
                        "pair_delta_realized": 0,
                        "correct": int(v_clean["correct"]),
                        "failure_reason": v_clean["failure_reason"],
                        "answer_found": v_clean["answer_found"],
                        "answer_line_count": v_clean["answer_line_count"],
                        "scored_text": gen_out["scored_text"],
                    }
                    fout.write(json.dumps(clean_rec) + "\n")
                    fout.flush()
                    task_records.append(clean_rec)
                    counts["clean"][item.complexity][0] += int(v_clean["correct"])
                    counts["clean"][item.complexity][1] += 1

                # 2. Paired (burst, iid_matched) for EVERY (k_idx, eta)
                for k_idx in range(args.k_seeds):
                    for eta in args.etas:
                        burst_key_name = f"burst_eta_{eta:.2f}"
                        iid_key_name = f"iid_matched_eta_{eta:.2f}"
                        if (
                            (task_type, instance_id, burst_key_name, k_idx) in completed_keys
                            and (task_type, instance_id, iid_key_name, k_idx) in completed_keys
                        ):
                            continue

                        sched_seed = derive_schedule_seed(
                            args.base_seed, task_type, item.level, item.item_idx, k_idx, eta
                        )
                        sched_burst, sched_iid = build_p27_schedules(
                            n_layers=n_layers,
                            n_heads=n_heads,
                            max_steps=window_steps,
                            target_budget_ratio=args.budget_ratio,
                            burst_len=args.burst_len,
                            min_gap=args.min_gap,
                            head_fraction=eta,
                            seed=sched_seed,
                        )

                        pair_outputs: dict[str, tuple[dict[str, Any], dict[str, Any], MaskSchedule]] = {}
                        for arm_name, sched in (("burst", sched_burst), ("iid_matched", sched_iid)):
                            if args.dry_run:
                                gen_out = {
                                    "scored_text": "ANSWER: 0",
                                    "n_generated_tokens": window_steps + 1,
                                    "hook_steps": window_steps,
                                    "finish_reason": "dry_run",
                                    "realized_head_tokens": sched.total_budget,
                                    "planned_up_to_hook": sched.total_budget,
                                    "tau_token": window_steps + 1,
                                    "natural_eos_found": False,
                                    "realized_before_tau": sched.total_budget,
                                }
                            else:
                                assert loaded is not None
                                gen_out = _generate_fixed_window(
                                    loaded.model,
                                    loaded.tokenizer,
                                    loaded.device,
                                    item.prompt,
                                    sched,
                                    window_steps,
                                    early_stop_eos=args.early_stop_eos,
                                )
                            v_res = verify_task_detailed(item, gen_out["scored_text"])
                            pair_outputs[arm_name] = (gen_out, v_res, sched)

                        g_burst = pair_outputs["burst"][0]
                        g_iid = pair_outputs["iid_matched"][0]
                        pair_delta = g_burst["realized_head_tokens"] - g_iid["realized_head_tokens"]
                        if args.early_stop_eos:
                            invariant_bad = (
                                g_burst["realized_head_tokens"] != g_burst["planned_up_to_hook"]
                                or g_iid["realized_head_tokens"] != g_iid["planned_up_to_hook"]
                                or g_burst["hook_steps"] != max(0, g_burst["n_generated_tokens"] - 1)
                                or g_iid["hook_steps"] != max(0, g_iid["n_generated_tokens"] - 1)
                            )
                        else:
                            invariant_bad = (
                                pair_delta != 0
                                or g_burst["realized_head_tokens"] != sched_burst.total_budget
                                or g_iid["realized_head_tokens"] != sched_iid.total_budget
                                or g_burst["hook_steps"] != window_steps
                                or g_iid["hook_steps"] != window_steps
                            )
                        if invariant_bad:
                            budget_violations += 1
                            if not args.allow_budget_mismatch:
                                raise RuntimeError(
                                    f"Realized budget invariant violated at {instance_id} "
                                    f"k={k_idx} eta={eta:.2f}: burst={g_burst['realized_head_tokens']} "
                                    f"(planned={sched_burst.total_budget}, planned_hook={g_burst['planned_up_to_hook']}, steps={g_burst['hook_steps']}), "
                                    f"iid={g_iid['realized_head_tokens']} (planned={sched_iid.total_budget}, "
                                    f"planned_hook={g_iid['planned_up_to_hook']}, steps={g_iid['hook_steps']}, target_steps={window_steps})"
                                )

                        for arm_name, arm_key in (
                            ("burst", burst_key_name),
                            ("iid_matched", iid_key_name),
                        ):
                            if (task_type, instance_id, arm_key, k_idx) in completed_keys:
                                continue
                            gen_out, v_res, sched = pair_outputs[arm_name]
                            rec = {
                                "model": args.model,
                                "stage": args.stage,
                                "task_type": task_type,
                                "level": item.level,
                                "complexity": item.complexity,
                                "item_idx": item.item_idx,
                                "instance_id": instance_id,
                                "arm": arm_name,
                                "arm_key": arm_key,
                                "eta": eta,
                                "k_idx": k_idx,
                                "schedule_seed": sched_seed,
                                "schedule_checksum": schedule_checksum(sched),
                                "window_steps": window_steps,
                                "hook_steps": gen_out["hook_steps"],
                                "n_generated_tokens": gen_out["n_generated_tokens"],
                                "finish_reason": gen_out["finish_reason"],
                                "tau_token": gen_out["tau_token"],
                                "natural_eos_found": gen_out["natural_eos_found"],
                                "planned_budget": sched.total_budget,
                                "realized_head_tokens": gen_out["realized_head_tokens"],
                                "realized_before_tau": gen_out["realized_before_tau"],
                                "pair_delta_realized": pair_delta,
                                "correct": int(v_res["correct"]),
                                "failure_reason": v_res["failure_reason"],
                                "answer_found": v_res["answer_found"],
                                "answer_line_count": v_res["answer_line_count"],
                                "scored_text": gen_out["scored_text"],
                            }
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()
                            task_records.append(rec)
                            counts[arm_key][item.complexity][0] += int(v_res["correct"])
                            counts[arm_key][item.complexity][1] += 1

            c_by_arm: dict[str, list[float]] = {}
            k_by_arm: dict[str, list[float]] = {}
            n_by_arm: dict[str, list[float]] = {}
            for arm_key, comp_map in counts.items():
                sorted_c = sorted(comp_map.keys())
                c_by_arm[arm_key] = [float(c) for c in sorted_c]
                k_by_arm[arm_key] = [float(comp_map[c][0]) for c in sorted_c]
                n_by_arm[arm_key] = [float(comp_map[c][1]) for c in sorted_c]

            # Per-(arm, level) counts, format failures, missing-natural-EOS, and quality gate (C-1)
            cell_stats: dict[tuple[str, int], dict[str, Any]] = {}
            for r in task_records:
                ak = str(r["arm_key"])
                lvl = int(r["level"])
                cell = cell_stats.setdefault(
                    (ak, lvl),
                    {
                        "complexity": int(r["complexity"]),
                        "k": 0,
                        "n": 0,
                        "format_failures": 0,
                        "not_natural_eos": 0,
                        "sum_realized_before_tau": 0.0,
                        "sum_planned_budget": 0.0,
                    },
                )
                cell["n"] += 1
                cell["k"] += int(r["correct"])
                if r["failure_reason"] not in ("ok", "wrong_value"):
                    cell["format_failures"] += 1
                if not r["natural_eos_found"]:
                    cell["not_natural_eos"] += 1
                cell["sum_realized_before_tau"] += float(r.get("realized_before_tau", 0))
                cell["sum_planned_budget"] += float(r.get("planned_budget", 0))

            counts_by_arm_level: dict[str, dict[str, Any]] = defaultdict(dict)
            max_cell_fmt_fail = 0.0
            max_clean_no_eos = 0.0
            for (ak, lvl), cs in sorted(cell_stats.items()):
                n_c = cs["n"]
                fmt_rate = cs["format_failures"] / n_c
                no_eos_rate = cs["not_natural_eos"] / n_c
                max_cell_fmt_fail = max(max_cell_fmt_fail, fmt_rate)
                if ak == "clean":
                    max_clean_no_eos = max(max_clean_no_eos, no_eos_rate)
                counts_by_arm_level[ak][str(lvl)] = {
                    "complexity": cs["complexity"],
                    "k": cs["k"],
                    "n": n_c,
                    "accuracy": cs["k"] / n_c,
                    "format_failures": cs["format_failures"],
                    "format_failure_rate": fmt_rate,
                    "not_natural_eos_count": cs["not_natural_eos"],
                    "not_natural_eos_rate": no_eos_rate,
                    "mean_realized_before_tau": cs["sum_realized_before_tau"] / n_c,
                    "mean_planned_budget": cs["sum_planned_budget"] / n_c,
                }

            min_level_str = str(min(levels))
            clean_cmin_acc = counts_by_arm_level.get("clean", {}).get(min_level_str, {}).get("accuracy", 0.0)
            diagnostics_by_task[task_type] = {
                "counts_by_arm_level": dict(counts_by_arm_level),
                "quality_gate": {
                    "max_cell_format_failure_rate": max_cell_fmt_fail,
                    "all_cells_pass_format_gate": bool(max_cell_fmt_fail <= 0.10),
                    "max_clean_not_natural_eos_rate": max_clean_no_eos,
                    "clean_no_eos_gate_pass": bool(max_clean_no_eos <= 0.10),
                    "clean_cmin_accuracy": clean_cmin_acc,
                    "clean_cmin_gate_pass": bool(clean_cmin_acc >= 0.85),
                },
            }

            if not args.dry_run:
                sfit = fit_gamma_surface(c_by_arm, k_by_arm, n_by_arm, fit_alpha=False)
                surface_summaries[task_type] = asdict(sfit)
                predictive_summaries[task_type] = leave_one_level_out_predictive_check(
                    c_by_arm, k_by_arm, n_by_arm, fit_alpha=False
                )
                all_primary_converged = all_primary_converged and sfit.converged
                boot = stratified_surface_bootstrap(
                    task_records,
                    etas=args.etas,
                    n_boot=args.n_boot,
                    seed=args.base_seed,
                    fit_alpha=False,
                )
                bootstrap_summaries[task_type] = boot
                all_ci_valid = all_ci_valid and bool(boot["ci_valid"])
                if args.fit_alpha:
                    sfit_free = fit_gamma_surface(c_by_arm, k_by_arm, n_by_arm, fit_alpha=True)
                    sensitivity_summaries[task_type] = asdict(sfit_free)
            else:
                surface_summaries[task_type] = {
                    "dry_run": True,
                    "arms": sorted(c_by_arm.keys()),
                    "n_records": len(task_records),
                }
                predictive_summaries[task_type] = {"dry_run": True}
                bootstrap_summaries[task_type] = {"dry_run": True, "ci_valid": False}

    analysis_valid = (
        not args.dry_run
        and not args.allow_budget_mismatch
        and budget_violations == 0
        and all_primary_converged
        and all_ci_valid
    )
    summary = _sanitize_json(
        {
            "model": args.model,
            "model_commit_hash": model_commit,
            "model_dims": {"n_layers": n_layers, "n_heads": n_heads},
            "stage": args.stage,
            "tasks": list(args.tasks),
            "levels_by_task": levels_by_task,
            "base_seed": args.base_seed,
            "budget_ratio": args.budget_ratio,
            "burst_len": args.burst_len,
            "min_gap": args.min_gap,
            "max_new_tokens": args.max_new_tokens,
            "etas": list(args.etas),
            "n_items": args.n_items,
            "k_seeds": args.k_seeds,
            "fit_alpha_sensitivity": args.fit_alpha,
            "n_boot": args.n_boot,
            "allow_budget_mismatch": args.allow_budget_mismatch,
            "early_stop_eos": args.early_stop_eos,
            "dry_run": args.dry_run,
            "results_file": str(results_path),
            "budget_violations": budget_violations,
            "analysis_valid": analysis_valid,
            "surface_fits": surface_summaries,
            "predictive_checks": predictive_summaries,
            "diagnostics_by_task": diagnostics_by_task,
            "bootstrap_ci95": bootstrap_summaries,
            "sensitivity_free_alpha": sensitivity_summaries,
        }
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Run Threshold scaling sweep via RunManager (default) or explicit output/resume directory."""
    validate_stage_args(args)
    if args.resume_dir is not None:
        return _execute_sweep(args, Path(args.resume_dir))
    if args.output_dir is not None:
        return _execute_sweep(args, Path(args.output_dir))

    with RunManager("p27_threshold", config=vars(args), slug=f"{args.model}-{args.stage}") as run:
        return _execute_sweep(args, run.run_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Threshold scaling sweep.")
    parser.add_argument("--model", default="qwen3-8b", help="Model config name in configs/models/")
    parser.add_argument("--stage", default="pilot", choices=["pilot", "confirmatory", "custom"])
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["addition", "list_reversal", "tower_of_hanoi"],
        choices=["addition", "list_reversal", "tower_of_hanoi"],
    )
    parser.add_argument("--levels", nargs="+", type=int, default=None)
    parser.add_argument("--etas", nargs="+", type=float, default=list(DEFAULT_ETAS))
    parser.add_argument("--n-items", type=int, default=40)
    parser.add_argument("--k-seeds", type=int, default=3)
    parser.add_argument("--budget-ratio", type=float, default=0.04)
    parser.add_argument("--burst-len", type=int, default=3)
    parser.add_argument("--min-gap", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--fit-alpha", action="store_true")
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--allow-budget-mismatch", action="store_true")
    parser.add_argument("--early-stop-eos", action="store_true")
    parser.add_argument("--output-dir", default=None, help="Optional explicit dir (bypasses RunManager)")
    parser.add_argument("--resume-dir", default=None, help="Existing run dir to resume")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_sweep(args)


if __name__ == "__main__":
    main()
