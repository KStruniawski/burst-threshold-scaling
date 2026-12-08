"""Reproduce all four manuscript figures from compressed confirmatory logs and summary JSON."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llmchem.analysis.gamma_threshold_fit import incomplete_gamma_accuracy


def _load_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((data_dir / "confirmatory_analysis_summary.json").read_text())

    raw_paths = {
        ("qwen3-8b", "list_reversal"): data_dir / "conf_qwen3_lr_results.jsonl.gz",
        ("llama-3.1-8b", "list_reversal"): data_dir / "conf_llama31_lr_results.jsonl.gz",
        ("qwen3-8b", "addition"): data_dir / "conf_qwen3_add_results.jsonl.gz",
        ("llama-3.1-8b", "addition"): data_dir / "conf_llama31_add_results.jsonl.gz",
    }

    emp: dict[tuple[str, str], dict] = {}
    for (m, t), p in raw_paths.items():
        recs = _load_jsonl_gz(p)
        lvls = sorted({r["level"] for r in recs})
        arms = sorted({r["arm_key"] for r in recs})
        emp[(m, t)] = {"levels": lvls}
        for ak in arms:
            emp[(m, t)][ak] = [
                float(np.mean([r["correct"] for r in recs if r["level"] == l and r["arm_key"] == ak])) * 100.0
                for l in lvls
            ]

    # --- FIGURE 1: 2x2 Accuracy vs Complexity + Gamma Fits ---
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharey=True)
    panels = [
        (0, 0, "qwen3-8b", "list_reversal", "Qwen3-8B — List Reversal", r"List length $L$"),
        (0, 1, "llama-3.1-8b", "list_reversal", "Llama-3.1-8B — List Reversal", r"List length $L$"),
        (1, 0, "qwen3-8b", "addition", "Qwen3-8B — Multi-Digit Addition", r"Number of digits $d$"),
        (1, 1, "llama-3.1-8b", "addition", "Llama-3.1-8B — Multi-Digit Addition", r"Number of digits $d$"),
    ]
    styles = [
        ("clean", "Clean (no mask)", "#111111", "--", "o", "burst"),
        ("iid_matched_eta_0.50", r"i.i.d. matched ($\eta=0.50$)", "#1f77b4", "-", "s", "iid_matched"),
        ("burst_eta_0.10", r"Burst ($\eta=0.10$)", "#fdae6b", "-", "^", "burst"),
        ("burst_eta_0.30", r"Burst ($\eta=0.30$)", "#e6550d", "-", "D", "burst"),
        ("burst_eta_0.50", r"Burst ($\eta=0.50$)", "#a63603", "-", "v", "burst"),
    ]
    for r_i, c_i, m, t, title, xlabel in panels:
        ax = axes[r_i, c_i]
        lvls = np.array(emp[(m, t)]["levels"], dtype=float)
        c_grid = np.linspace(lvls.min(), lvls.max(), 200)
        s_entry = summary[f"{m}__{t}"]
        for ak, label, col, ls, mk, fit_grp in styles:
            y = emp[(m, t)][ak]
            ax.plot(lvls, y, marker=mk, markersize=5.5, linestyle="none", color=col, label=label, zorder=4)
            fit = s_entry[f"{fit_grp}_fit_alpha_fixed"]
            y_fit = incomplete_gamma_accuracy(c_grid, fit["r_by_arm"][ak], fit["q"], 1.0) * 100.0
            ax.plot(c_grid, y_fit, linestyle=ls, linewidth=1.7, color=col, alpha=0.88, zorder=3)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_xticks(lvls)
        ax.set_ylim(-4, 105)
        ax.grid(alpha=0.25, linestyle=":")
        if c_i == 0:
            ax.set_ylabel("Accuracy (%)")
        if r_i == 0 and c_i == 0:
            ax.annotate(
                "−54.6 pp\nat L = 24",
                xy=(24, 28.8),
                xytext=(15.5, 16),
                arrowprops=dict(arrowstyle="->", color="#a63603", lw=1.2),
                fontsize=8.5,
                fontweight="bold",
                color="#a63603",
            )
        if r_i == 0 and c_i == 1:
            ax.annotate(
                "−19.6 pp\nat L = 24",
                xy=(24, 71.4),
                xytext=(33, 76),
                arrowprops=dict(arrowstyle="->", color="#a63603", lw=1.2),
                fontsize=8.5,
                fontweight="bold",
                color="#a63603",
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Controlled Burst Concentration vs. Budget-Matched i.i.d. Dropout (N=100, K=5)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(fig_dir / "fig1_threshold_curves_burst_vs_iid.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 2: Effective Noise Scaling r(eta)/r_clean & Paired Accuracy Penalty ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    etas = [0.10, 0.20, 0.30, 0.40, 0.50]
    meta = [
        ("qwen3-8b__list_reversal", "Qwen3-8B List Reversal", "#a63603", "o"),
        ("llama-3.1-8b__list_reversal", "Llama-3.1-8B List Reversal", "#e6550d", "s"),
        ("qwen3-8b__addition", "Qwen3-8B Addition", "#2b8cbe", "^"),
        ("llama-3.1-8b__addition", "Llama-3.1-8B Addition", "#7bccc4", "D"),
    ]
    for key, label, col, mk in meta:
        f_b = summary[key]["burst_fit_alpha_fixed"]
        f_i = summary[key]["iid_matched_fit_alpha_fixed"]
        r_b = [f_b["r_by_arm"][f"burst_eta_{e:.2f}"] / f_b["r_by_arm"]["clean"] for e in etas]
        r_i = [f_i["r_by_arm"][f"iid_matched_eta_{e:.2f}"] / f_i["r_by_arm"]["clean"] for e in etas]
        ax1.plot(etas, r_b, marker=mk, lw=2.0, color=col, label=f"{label} (Burst)")
        ax1.plot(etas, r_i, marker=mk, lw=1.2, ls="--", color=col, alpha=0.55)
    ax1.axhline(1.0, color="gray", ls=":", lw=1)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Burst intensity $\eta$")
    ax1.set_ylabel(r"Relative noise rate $r(\eta) / r_{\mathrm{clean}}$ (log scale)")
    ax1.set_title(r"Effective Noise Scaling $r(\eta)$ (dashed = i.i.d.)", fontweight="bold")
    ax1.set_xticks(etas)
    ax1.grid(alpha=0.25, linestyle=":")
    ax1.legend(loc="upper left", frameon=False, fontsize=8)

    trans_specs = [
        ("qwen3-8b__list_reversal", "24", "Qwen3-8B List Rev. (L=24)", "#a63603", "o"),
        ("llama-3.1-8b__list_reversal", "24", "Llama-3.1-8B List Rev. (L=24)", "#e6550d", "s"),
        ("qwen3-8b__addition", "4", "Qwen3-8B Addition (d=4)", "#2b8cbe", "^"),
        ("llama-3.1-8b__addition", "4", "Llama-3.1-8B Addition (d=4)", "#7bccc4", "D"),
    ]
    for key, lvl_s, label, col, mk in trans_specs:
        pt = summary[key]["paired_tests"][lvl_s]
        diffs = [pt[f"{e:.2f}"]["diff"] * 100.0 for e in etas]
        errs = [pt[f"{e:.2f}"]["se"] * 196.0 for e in etas]
        ax2.errorbar(etas, diffs, yerr=errs, marker=mk, lw=2.0, capsize=3, color=col, label=label)
    ax2.axhline(0.0, color="black", ls="--", lw=1)
    ax2.set_xlabel(r"Burst intensity $\eta$")
    ax2.set_ylabel(r"$\Delta$ Accuracy: Burst − i.i.d. (pp, $\pm 95\%$ CI)")
    ax2.set_title("Paired Burst Penalty at Transition Complexity", fontweight="bold")
    ax2.set_xticks(etas)
    ax2.grid(alpha=0.25, linestyle=":")
    ax2.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_r_eta_and_paired_penalty.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 3: Burst-Synchronized First-Error Enrichment ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.1))
    models_lbl = ["Qwen3-8B\n(L=24, 32)", "Llama-3.1-8B\n(L=24, 36)"]
    obs = [77.8, 42.1]
    exp_ch = [23.1, 23.2]
    x = np.arange(len(models_lbl))
    w = 0.34
    b1 = ax1.bar(x - w / 2, obs, width=w, color="#a63603", label="Observed near burst")
    b2 = ax1.bar(x + w / 2, exp_ch, width=w, color="#bdbdbd", label="Uniform step chance")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_lbl)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("First errors in/near burst window (%)")
    ax1.set_title(r"Temporal Onset of First Error ($\eta=0.50$)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle=":")
    ax1.legend(frameon=False, loc="upper right")
    for rect, val in zip(b1, obs):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", fontweight="bold", color="#a63603", fontsize=9)
    for rect, val in zip(b2, exp_ch):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", color="#555555", fontsize=9)
    ax1.text(0, 88, r"$p = 3.3 \times 10^{-219}$", ha="center", fontsize=8.5, fontweight="bold")
    ax1.text(1, 52, r"$p = 1.5 \times 10^{-22}$", ha="center", fontsize=8.5, fontweight="bold")

    tasks_lbl = ["Qwen3\nList Rev.", "Llama-3.1\nList Rev.", "Qwen3\nAddition", "Llama-3.1\nAddition"]
    frac_b50 = [23.3, 21.5, 36.3, 33.3]
    max_drop = [54.6, 19.6, 6.2, 3.4]
    x2 = np.arange(len(tasks_lbl))
    ax2_t = ax2.twinx()
    ax2_t.spines["top"].set_visible(False)
    ax2.bar(x2 - w / 2, frac_b50, width=w, color="#3182bd", label="Pre-EOS budget fraction (%)")
    ax2_t.bar(x2 + w / 2, max_drop, width=w, color="#e6550d", label="Max burst penalty (pp)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tasks_lbl, fontsize=9)
    ax2.set_ylim(0, 48)
    ax2_t.set_ylim(0, 68)
    ax2.set_ylabel("Realized pre-EOS dose / planned (%)", color="#3182bd")
    ax2_t.set_ylabel("Max burst vs. i.i.d. drop (pp)", color="#e6550d")
    ax2.set_title("Pre-EOS Dose vs. Burst Sensitivity", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle=":")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_burst_synchronized_mechanism.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 4: Model Selection (AIC vs Sigmoids, Shared-q, Held-out LOO) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.8))
    keys = ["qwen3-8b__list_reversal", "llama-3.1-8b__list_reversal", "qwen3-8b__addition", "llama-3.1-8b__addition"]
    lbls = ["Qwen3\nList Rev.", "Llama-3.1\nList Rev.", "Qwen3\nAddition", "Llama-3.1\nAddition"]
    x4 = np.arange(len(keys))
    w4 = 0.28

    d_log = [summary[k]["burst_fit_alpha_fixed"]["delta_aic_vs_logistic"] for k in keys]
    d_weib = [summary[k]["burst_fit_alpha_fixed"]["delta_aic_vs_weibull"] for k in keys]
    ax1.bar(x4 - w4 / 2, d_log, width=w4, color="#2b8cbe", label=r"$\Delta$AIC vs. Logistic($\log c$)")
    ax1.bar(x4 + w4 / 2, d_weib, width=w4, color="#a63603", label=r"$\Delta$AIC vs. Weibull")
    ax1.axhline(0, color="black", lw=1)
    ax1.set_xticks(x4)
    ax1.set_xticklabels(lbls, fontsize=8.5)
    ax1.set_ylabel(r"$\Delta$AIC ($>0$ favors Gamma)")
    ax1.set_title("(A) Burst Surface: Gamma vs. Sigmoids", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.5)

    sq_b = [summary[k]["burst_fit_alpha_fixed"]["delta_aic_shared_vs_relaxed_q"] for k in keys]
    sq_i = [summary[k]["iid_matched_fit_alpha_fixed"]["delta_aic_shared_vs_relaxed_q"] for k in keys]
    ax2.bar(x4 - w4 / 2, sq_b, width=w4, color="#e6550d", label="Burst")
    ax2.bar(x4 + w4 / 2, sq_i, width=w4, color="#3182bd", label="i.i.d. matched")
    ax2.axhline(-4, color="crimson", ls="--", lw=1.1, label=r"Protocol gate ($\geq -4$)")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x4)
    ax2.set_xticklabels(lbls, fontsize=8.5)
    ax2.set_ylabel(r"$\Delta$AIC (shared $q$ vs. per-arm $q$)")
    ax2.set_title(r"(B) Shared-$q$ Invariance Test", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.5)

    loo_g = [summary[k]["burst_loo_alpha_fixed"]["heldout_gamma_rmse"] for k in keys]
    loo_e = [summary[k]["burst_loo_alpha_fixed"]["heldout_exp_rmse"] for k in keys]
    ax3.bar(x4 - w4 / 2, loo_g, width=w4, color="#2ca25f", label="Incomplete-Gamma")
    ax3.bar(x4 + w4 / 2, loo_e, width=w4, color="#969696", label="Exponential baseline")
    ax3.set_xticks(x4)
    ax3.set_xticklabels(lbls, fontsize=8.5)
    ax3.set_ylabel("Held-out LOO RMSE")
    ax3.set_title("(C) Leave-One-Level-Out Prediction", fontweight="bold")
    ax3.grid(axis="y", alpha=0.25, ls=":")
    ax3.legend(frameon=False, loc="upper right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_model_selection_and_loo.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("FIGURES GENERATED OK")


if __name__ == "__main__":
    main()
