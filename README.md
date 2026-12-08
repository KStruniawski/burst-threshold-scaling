# Burst Threshold Scaling in Autoregressive Transformers

Code, unit tests, and confirmatory experimental logs ($112{,}200$ generations) for:

> **Interventional Threshold Error Scaling in Autoregressive Transformers Under Temporally Concentrated Attention-Head Dropout**  
> Karol Struniawski (Institute of Information Technology, Warsaw University of Life Sciences -- SGGW, Poland)

## Repository Layout

- `src/llmchem/benchmarks/algorithmic_tasks.py`: Deterministic SHA-256-seeded generators and full-grammar verifiers for `list_reversal` and `addition`.
- `src/llmchem/interventions/burst_head_mask.py`: Attention output projection (`self_attn.o_proj`) masking hooks and `MaskSchedule` primitives.
- `src/llmchem/analysis/gamma_threshold_fit.py`: Regularized incomplete-gamma MLE/NLS surface fitting, Logistic($\log c$) and Weibull baselines, stratified cluster bootstrap, and leave-one-level-out predictive checks.
- `runners/run_p27_threshold.py`: Budget-matched interventional experiment runner (`--early-stop-eos`, `--resume-dir`, exact $\Delta B = 0$ parity).
- `scripts/generate_figures.py`: Reproduces manuscript Figures 1, 2, and 4 directly from `data/confirmatory_analysis_summary.json` and `data/*.jsonl.gz`, and renders Figure 3 from the mechanistic audit statistics in `data/confirmatory_mechanistic_audit.md`.
- `data/`: Compressed confirmatory generation logs (`*_results.jsonl.gz`, $112{,}200$ records total), `confirmatory_analysis_summary.json`, and `confirmatory_mechanistic_audit.md`.
- `tests/test_p27_threshold_pipeline.py`: End-to-end unit and integration tests.

## Quick Verification (Python $\ge 3.11$)

```bash
pip install -e ".[dev]"
pytest tests/test_p27_threshold_pipeline.py -v
python scripts/generate_figures.py
```
