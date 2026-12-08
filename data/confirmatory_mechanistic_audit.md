# Confirmatory Protocol Audit & Mechanistic Follow-Up Analyses (`2026-12-01`)

All analyses below were computed locally (zero GPU) on the 4 completed confirmatory datasets (`112,200` records total).

## 1. Per-Cell Quality Gates, EOS-Truncated Budget Parity & Joint-Surface $q$

| Dataset | $a_{\text{clean}}(c_{\min})$ | Cells format-fail $>0.10$ | Cells not-EOS $>0.10$ | Median $\Delta \mathcal{B}_{<\tau}$ (`burst - iid`) | 11-arm joint $\hat{q}$ (vs bootstrap 95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen3-8b` `list_reversal` | `1.000` (`L=8`) | `0` | `0` | `-24.0` | `0.840` (`[0.750, 0.961]`) |
| `llama-3.1-8b` `list_reversal` | `0.990` (`L=12`) | `0` | `0` | `+14.5` | `5.137` (`[3.982, 6.917]`) |
| `qwen3-8b` `addition` | `1.000` (`d=2`) | `0` | `0` | `0.0` | `1.844` (`[1.581, 2.308]`) |
| `llama-3.1-8b` `addition` | `0.960` (`d=2`) | `2` (`d=5 burst_0.50: 0.104`, `d=6 iid_0.40: 0.110`) | `0` | `0.0` | `2.434` (`[2.191, 2.745]`) |

- **Joint $q$ reconciliation:** In all 4 datasets, the 11-arm joint `fit_gamma_surface` estimate $\hat{q}$ falls squarely inside the 11-arm `stratified_surface_bootstrap` 95% CI (the earlier `1.052` on `qwen3-8b LR` was from the 6-arm `burst`-only fit).
- **Dose-before-EOS ruling out dose artifact:** `addition` actually receives a *higher* fraction of planned head-token budget before natural EOS (`frac_budget = 0.328–0.363`) than `list_reversal` (`0.215–0.233`), yet shows minimal/null burst penalty. Median `realized_before_tau` differences between `burst` and `iid_matched` are $\le 0$ on `qwen3-8b LR` (`-24.0`) and `0.0` on `addition`.

## 2. Burst-Synchronized First-Error Enrichment (`list_reversal`, `burst_eta_0.50`)

Reconstructing exact SHA-256 burst schedules (`build_p27_schedules`) and mapping the 0-indexed first mismatched list element to its decode step (`est_step`), we test whether the first error falls inside or within 4 steps after a burst (`[est_step - 4, est_step + 1]`) vs. the exact per-trajectory uniform step-chance baseline:

- **`qwen3-8b` `list_reversal` (`L=24, 32`):** **`582 / 748` (`77.8%`)** first errors occur during/immediately after a burst vs. **`23.1%`** expected by chance (**binomial $p = 3.33 \times 10^{-219}$**; `med_pos = 0.312`).
- **`llama-3.1-8b` `list_reversal` (`L=24, 36`):** **`232 / 551` (`42.1%`)** first errors occur during/immediately after a burst vs. **`23.2%`** expected by chance (**binomial $p = 1.47 \times 10^{-22}$**; `med_pos = 0.000`).

This provides direct temporal-causality evidence that concentrated burst windows trigger trajectory failure within a few decode steps rather than merely reflecting static per-step convexity.

## 3. Raw Output Inspection at Clean Accuracy Cliffs

- **`qwen3-8b` `addition` `d=4` (`clean = 64.0%`, `36/100` failures):** `36/36` failures are pure `wrong_value` (0 format/no_answer errors). Step-by-step digit calculations (`d1..d4`) are often correct, with errors occurring during final multi-digit assembly on the `ANSWER:` line (e.g., `d1=6, d2=3, d3=8, d4=0, c=1 -> ANSWER: 10830` instead of `10836`).
- **`llama-3.1-8b` `list_reversal` `L=24 -> 36` (`93.0% -> 17.0%`):** `82/83` failures at `L=36` are pure `wrong_value` (`invalid_grammar=1`), predominantly element omissions/insertions (`len_mismatch = 60/87` across `L=24, 36`) and early-index misordering (`med_pos = 0.000`), confirming a genuine working-memory capacity cliff rather than a formatting or truncation artifact.
