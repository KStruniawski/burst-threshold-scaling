"""Unit & integration tests for Paper 27 threshold scaling pipeline (Stage 2)."""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy import special
from transformers import LlamaConfig, LlamaForCausalLM

from llmchem.analysis.gamma_threshold_fit import (
    SurfaceFitResult,
    fit_gamma_surface,
    fit_incomplete_gamma,
    incomplete_gamma_accuracy,
    stratified_surface_bootstrap,
    threshold_complexity_c50,
)
from llmchem.benchmarks.algorithmic_tasks import (
    generate_dataset,
    generate_task,
    task_window_tokens,
    verify_task,
    verify_task_detailed,
)
from runners.run_p27_threshold import (
    _generate_fixed_window,
    build_p27_schedules,
    derive_schedule_seed,
    parse_args,
    run_sweep,
    validate_stage_args,
)


# ---------------------------------------------------------------------------
# 1. Hanoi Uniqueness (R4), No Hint Leak (N2) & Strict Verifiers (R2, m1)
# ---------------------------------------------------------------------------


def test_hanoi_without_replacement_and_no_format_hint_leak():
    for n in (2, 3, 4):
        for seed in (0, 1, 2, 42):
            ds = generate_dataset("tower_of_hanoi", levels=[n], n_per_level=100, base_seed=seed)
            assert len({t.prompt for t in ds}) == 100
            assert len({tuple(t.ground_truth) for t in ds}) == 100
            for t in ds[:5]:
                assert t.complexity == (2**n) - 1
                # N2: format placeholder must not name any real move of the instance
                first_move = f"{t.ground_truth[0][0]}->{t.ground_truth[0][1]}"
                assert first_move not in t.prompt.split("ANSWER:")[-1]


def test_strict_answer_line_parser_crlf_and_conflict_rejection():
    add_task = generate_task("addition", level=4, seed=42, item_idx=0)
    ans = str(add_task.ground_truth)

    assert verify_task(add_task, f"Step 1\nANSWER: {ans}")
    assert verify_task(add_task, f"ANSWER: {ans}\nANSWER: {ans}")
    # m1: CRLF handling
    assert verify_task(add_task, f"Step 1\r\nANSWER: {ans}\r\n")
    res_crlf_conflict = verify_task_detailed(add_task, f"ANSWER: 0\r\nANSWER: {ans}\r\n")
    assert not res_crlf_conflict["correct"]
    assert res_crlf_conflict["failure_reason"] == "ambiguous_multiple_answers"

    # R2: No newline bleed across empty ANSWER: line
    res_newline = verify_task_detailed(add_task, f"ANSWER:\n{ans}")
    assert not res_newline["correct"]
    assert res_newline["failure_reason"] == "empty_answer"

    # R2: Conflicting multiple ANSWER lines rejected
    res_conflict = verify_task_detailed(add_task, f"ANSWER: {ans}\nANSWER: 0")
    assert not res_conflict["correct"]
    assert res_conflict["failure_reason"] == "ambiguous_multiple_answers"

    # R2: Inline alternative rejected by fullmatch
    res_alt = verify_task_detailed(add_task, f"ANSWER: {ans} or 0")
    assert not res_alt["correct"]
    assert res_alt["failure_reason"] == "invalid_grammar"

    # R2: Missing ANSWER line
    res_missing = verify_task_detailed(add_task, f"The sum is {ans}.")
    assert not res_missing["correct"]
    assert res_missing["failure_reason"] == "no_answer"


# ---------------------------------------------------------------------------
# 2. Incomplete-Gamma Math, Sensitivity (R6), Bootstrap (R5, m2)
# ---------------------------------------------------------------------------


def test_incomplete_gamma_q2_identity_c50_and_constant_r2():
    c = np.array([2.0, 4.0, 8.0, 16.0])
    r, q, alpha = 0.015, 8.0, 1.0
    vals = incomplete_gamma_accuracy(c, r, q, alpha)
    expected = special.gammainc(q / 2.0, q / (2.0 * r * (c ** (2.0 * alpha))))
    np.testing.assert_allclose(vals, expected, rtol=1e-12)
    assert np.all(np.diff(vals) < 0)

    vals_q2 = incomplete_gamma_accuracy(c, r, 2.0, 1.0)
    np.testing.assert_allclose(vals_q2, 1.0 - np.exp(-1.0 / (r * (c**2))), rtol=1e-12)

    c50 = threshold_complexity_c50(r, q, alpha)
    assert float(incomplete_gamma_accuracy(c50, r, q, alpha)) == pytest.approx(0.5, abs=1e-10)

    const_fit = fit_incomplete_gamma(c, np.full_like(c, 50.0), np.full_like(c, 50.0))
    assert np.isnan(const_fit.r2)


def test_fit_gamma_surface_free_alpha_and_ceiling_flag():
    c = np.array([4.0, 6.0, 8.0, 10.0, 12.0, 16.0])
    q_true = 8.0
    r_arms_true = {
        "clean": 0.004,
        "iid_matched_eta_0.40": 0.006,
        "burst_eta_0.40": 0.020,
    }
    c_by_arm = {arm: c for arm in r_arms_true}
    n_by_arm = {arm: np.full_like(c, 500.0) for arm in r_arms_true}
    k_by_arm = {
        arm: np.round(incomplete_gamma_accuracy(c, r_val, q_true, 1.0) * 500.0)
        for arm, r_val in r_arms_true.items()
    }
    # Force clean arm to 100% ceiling to test m2 non_identifiable_arms flag
    k_by_arm["clean"] = np.full_like(c, 500.0)

    sfit = fit_gamma_surface(c_by_arm, k_by_arm, n_by_arm, fit_alpha=False)
    assert sfit.converged
    assert "clean" in sfit.non_identifiable_arms
    assert np.isfinite(sfit.relaxed_q_aic)
    assert np.isnan(sfit.relaxed_q_and_alpha_aic)

    sfit_free = fit_gamma_surface(c_by_arm, k_by_arm, n_by_arm, fit_alpha=True)
    assert np.isnan(sfit_free.relaxed_q_aic)
    assert np.isfinite(sfit_free.relaxed_q_and_alpha_aic)


def test_bootstrap_realistic_runner_structure_and_failure_propagation():
    c = np.array([4.0, 6.0, 8.0, 10.0, 12.0, 16.0])
    q_true = 8.0
    r_arms = {"clean": 0.004, "iid_matched_eta_0.40": 0.006, "burst_eta_0.40": 0.020}
    rng = np.random.default_rng(11)
    records = []
    for c_val in c:
        for item_idx in range(30):
            p_clean = float(incomplete_gamma_accuracy(c_val, r_arms["clean"], q_true, 1.0))
            records.append(
                {
                    "complexity": float(c_val),
                    "item_idx": item_idx,
                    "arm_key": "clean",
                    "k_idx": 0,
                    "correct": int(rng.random() < p_clean),
                }
            )
            for k_idx in range(3):
                for ak in ("iid_matched_eta_0.40", "burst_eta_0.40"):
                    p = float(incomplete_gamma_accuracy(c_val, r_arms[ak], q_true, 1.0))
                    records.append(
                        {
                            "complexity": float(c_val),
                            "item_idx": item_idx,
                            "arm_key": ak,
                            "k_idx": k_idx,
                            "correct": int(rng.random() < p),
                        }
                    )

    boot = stratified_surface_bootstrap(records, etas=[0.40], n_boot=25, seed=42)
    assert boot["n_boot_converged"] == 25
    assert boot["n_boot_failed"] == 0
    assert boot["ci_valid"] is True
    assert boot["burst_minus_iid_r_ci95"]["0.40"][0] > 0.0
    assert boot["burst_minus_iid_c50_ci95"]["0.40"][1] < 0.0

    bad_fit = SurfaceFitResult(
        q=8.0,
        alpha_exp=1.0,
        r_by_arm={k: 0.01 for k in r_arms},
        c50_by_arm={k: 10.0 for k in r_arms},
        c50_in_range_by_arm={k: True for k in r_arms},
        log_likelihood=-10.0,
        deviance=1.0,
        aic=28.0,
        bic=30.0,
        r2=0.9,
        converged=False,
        at_boundary=True,
    )
    with patch("llmchem.analysis.gamma_threshold_fit.fit_gamma_surface", return_value=bad_fit):
        boot_fail = stratified_surface_bootstrap(records, etas=[0.40], n_boot=5, seed=42)
    assert boot_fail["ci_valid"] is False
    assert boot_fail["n_boot_failed"] == 5
    assert np.isnan(boot_fail["q_ci95"][0])


# ---------------------------------------------------------------------------
# 3. Cached HF `generate` + Natural EOS Tau Readout (N1) & Resume (N3)
# ---------------------------------------------------------------------------


class _StubTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = torch.tensor([[1, 5, 6, 7]], dtype=torch.long)
        mask = torch.ones_like(ids)

        class _Batch(dict):
            def to(self, device):
                return self

        return _Batch({"input_ids": ids, "attention_mask": mask})

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        toks = [int(x) for x in token_ids]
        if not toks:
            return ""
        if 2 in toks:
            return "ANSWER: 0\nFORCED_JUNK"
        return "ANSWER: 42"


def test_real_cached_llama_generate_natural_eos_readout_and_budget():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    model = LlamaForCausalLM(cfg).eval()
    tok = _StubTokenizer()
    window_steps = 25

    # N1: Set eos_token_id in BOTH tokenizer AND model.generation_config,
    # and force natural EOS at step tau=5 (middle of 25-step window).
    with torch.no_grad():
        probe_ids = model.generate(
            torch.tensor([[1, 5, 6, 7]], dtype=torch.long),
            max_new_tokens=6,
            do_sample=False,
            pad_token_id=0,
        )[0, 4:]
    # Pick a token emitted at step 5 that wasn't emitted at steps 0..4 (or wrap lm_head)
    eos_tok = 31
    orig_lm_head = model.lm_head
    call_counter = {"n": 0}

    class _MidEosHead(torch.nn.Module):
        def forward(self, hidden_states):
            logits = orig_lm_head(hidden_states)
            step = call_counter["n"]
            call_counter["n"] += 1
            if step == 5:
                logits[:, :, eos_tok] = 1e4
            else:
                logits[:, :, eos_tok] = -1e4
            return logits

    model.lm_head = _MidEosHead()
    tok.eos_token_id = eos_tok
    model.generation_config.eos_token_id = eos_tok

    sched_burst, sched_iid = build_p27_schedules(
        n_layers=4,
        n_heads=4,
        max_steps=window_steps,
        target_budget_ratio=0.04,
        burst_len=3,
        min_gap=2,
        head_fraction=0.40,
        seed=derive_schedule_seed(42, "addition", 4, 0, 0, 0.40),
    )

    call_counter["n"] = 0
    out_b = _generate_fixed_window(model, tok, "cpu", "Add 1+1", sched_burst, window_steps)
    call_counter["n"] = 0
    out_i = _generate_fixed_window(model, tok, "cpu", "Add 1+1", sched_iid, window_steps)

    # Natural EOS detected at tau_token=5 even with generation_config.eos_token_id set!
    assert out_b["natural_eos_found"] is True
    assert out_b["tau_token"] == 5
    assert out_b["scored_text"] == "ANSWER: 42"
    expected_before_tau = sum(len(h) for s, h in sched_burst.step_masks.items() if s < 4)
    assert out_b["realized_before_tau"] == expected_before_tau
    # Full intervention window still executes identically in both arms
    assert out_b["n_generated_tokens"] == window_steps + 1
    assert out_i["n_generated_tokens"] == window_steps + 1
    assert out_b["hook_steps"] == window_steps
    assert out_i["hook_steps"] == window_steps
    assert out_b["realized_head_tokens"] == sched_burst.total_budget
    assert out_i["realized_head_tokens"] == sched_iid.total_budget
    assert out_b["realized_head_tokens"] == out_i["realized_head_tokens"]

    # early-stop-eos: early_stop_eos=True must produce identical scored_text, tau_token, realized_before_tau
    call_counter["n"] = 0
    out_b_early = _generate_fixed_window(
        model, tok, "cpu", "Add 1+1", sched_burst, window_steps, early_stop_eos=True
    )
    assert out_b_early["natural_eos_found"] is True
    assert out_b_early["tau_token"] == out_b["tau_token"] == 5
    assert out_b_early["scored_text"] == out_b["scored_text"]
    assert out_b_early["realized_before_tau"] == out_b["realized_before_tau"]
    assert out_b_early["n_generated_tokens"] == 6
    assert out_b_early["hook_steps"] == 5
    assert out_b_early["realized_head_tokens"] == out_b_early["planned_up_to_hook"]


def test_stage_validation_resume_and_strict_json(tmp_path):
    for bad_args in (
        ["--stage", "pilot", "--n-items", "10", "--k-seeds", "3"],
        ["--stage", "pilot", "--n-items", "40", "--k-seeds", "2"],
        ["--stage", "confirmatory", "--n-items", "100", "--k-seeds", "3"],
        ["--stage", "pilot", "--allow-budget-mismatch"],
        ["--stage", "confirmatory", "--k-seeds", "5", "--n-items", "100", "--max-new-tokens", "64"],
        ["--stage", "custom", "--etas", "0.10", "0.101"],
    ):
        with pytest.raises(ValueError):
            validate_stage_args(parse_args(bad_args))

    args = parse_args(
        [
            "--stage",
            "custom",
            "--tasks",
            "addition",
            "--levels",
            "4",
            "--etas",
            "0.10",
            "0.40",
            "--n-items",
            "2",
            "--k-seeds",
            "2",
            "--output-dir",
            str(tmp_path),
            "--dry-run",
        ]
    )
    summary = run_sweep(args)
    assert summary["budget_violations"] == 0
    assert summary["tasks"] == ["addition"]
    # m7: strict RFC-8259 JSON (no NaN/Infinity)
    raw_summary = (tmp_path / "summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_summary and "Infinity" not in raw_summary

    # N3: Simulate interrupted pair (drop last iid record) and verify resume writes only missing arm
    jsonl_path = tmp_path / "results.jsonl"
    orig_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(orig_lines) == 18
    jsonl_path.write_text("\n".join(orig_lines[:-1]) + "\n", encoding="utf-8")

    resume_args = parse_args(
        [
            "--stage",
            "custom",
            "--tasks",
            "addition",
            "--levels",
            "4",
            "--etas",
            "0.10",
            "0.40",
            "--n-items",
            "2",
            "--k-seeds",
            "2",
            "--resume-dir",
            str(tmp_path),
            "--dry-run",
        ]
    )
    run_sweep(resume_args)
    recs = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 18
    assert all("scored_text" in r for r in recs)
    assert all(r["pair_delta_realized"] == 0 for r in recs)
    assert all(r["window_steps"] == task_window_tokens("addition", 4) for r in recs)
    assert all(r["hook_steps"] == r["window_steps"] for r in recs)
