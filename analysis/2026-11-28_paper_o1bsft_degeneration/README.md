# OLMo-2-1B-SFT step 0: degeneration flags (docs/decisions_paper.md P36, P45)

Input: `runs/o1bsft_ref_0f3782/eval/step_0/` (copied to `backups/gaivi/runs/o1bsft_ref_0f3782/eval/step_0/`).

Regenerate (CPU, a few seconds; the outputs must not exist yet):

    PYTHONPATH=. python -m loradiv.degeneration --eval-dir backups/gaivi/runs/o1bsft_ref_0f3782/eval/step_0 \
        --out analysis/2026-11-28_paper_o1bsft_degeneration --sheet

Files: `degeneration.parquet` (per sample), `degeneration_per_prompt.parquet` (n_clean, cosine_distance_v2),
`degeneration.json` (degenerate_rate and counts), `inspection.md` (manual check of the rule).
