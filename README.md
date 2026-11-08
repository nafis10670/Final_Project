# LoRA rank and output diversity in DPO

Final project for CIS 6930 Generative AI (USF, Fall 2026), by Nafis Saami Azad.

Preference tuning with DPO (Direct Preference Optimization) makes a model more helpful but narrows its outputs.
LoRA (low-rank adaptation) is reported to keep more output diversity than full fine-tuning, but a low-rank model may
keep diversity only because it moves less far from the starting model. This project asks:

> At a matched KL divergence from the reference model, does the LoRA rank used in DPO change how much output
> diversity is lost?

**Answer: no (H0 supported).** At matched KL, LoRA ranks 1, 4, 16 and 64 and full fine-tuning lose the same diversity
within a margin fixed before the main sweep (delta = 0.015 in cosine distance), at three values of beta, for two
LoRA placements, at matched reward, among high-quality responses only, and when response length is accounted for.

Main result (beta 0.1; D = mean diversity difference, LoRA minus full fine-tuning, over the shared KL range 0 to
7.0 nats; 90% hierarchical bootstrap intervals over 3 seeds per arm and 200 prompts; source
`analysis/2026-11-03_matched_kl/`):

| Arm | D (cosine distance) | 90% interval | Verdict at delta = 0.015 |
|---|---|---|---|
| LoRA r=1 | +0.0039 | [+0.0011, +0.0066] | equivalent (H0) |
| LoRA r=4 | +0.0058 | [+0.0009, +0.0109] | equivalent (H0) |
| LoRA r=16 | +0.0040 | [+0.0004, +0.0074] | equivalent (H0) |
| LoRA r=64 | +0.0067 | [+0.0034, +0.0098] | equivalent (H0) |

Ablations and robustness checks: `analysis/2026-11-05_*` (beta 0.05 and 0.5, LoRA placement, response length) and
`analysis/2026-11-07_*` (matched reward, joint KL and reward matching, per-prompt KL concentration,
quality-conditioned and across-input diversity, other diversity metrics). Each folder has a `report.md`.

Primary paper: Kirk et al., "Understanding the Effects of RLHF on LLM Generalisation and Diversity", ICLR 2024
(its per-input and across-input diversity framing). The code builds on TRL, PEFT, Transformers and vLLM; it does not
use the paper's repository.

## Setup in one paragraph

Policy and frozen reference: Qwen2.5-0.5B-Instruct. Training: TRL `DPOTrainer`, beta 0.1, a fixed 10k-pair subset
of UltraFeedback (`train_prefs`), 2 epochs, effective batch 32 (626 steps), 3 seeds per arm, learning rate tuned per
arm with an equal budget. Arms: LoRA r in {1, 4, 16, 64} on all linear layers (alpha = 2r), and full fine-tuning.
Evaluation at step 0 and 9 checkpoints: 200 open-ended prompts (100 NoveltyBench, 100 UltraFeedback `test_prefs`)
x 16 samples at temperature 1.0 with every truncation off; KL estimated from the policy's own samples with
teacher-forced log-probs; rewards from Skywork-Reward-V2-Llama-3.1-8B; diversity from all-mpnet-base-v2 embeddings
(mean pairwise cosine distance, the primary metric), Vendi, EAD and distinct-n. Analysis: diversity curves
interpolated onto a shared KL grid, a hierarchical bootstrap over seeds and prompts, and an equivalence test.

## Repository layout

```
configs/      base.yaml (frozen defaults), semester/ (one config per run, run lists, arms files), analysis.yaml
data/         train/validation IDs, the 200 eval prompts, the fallback's 50 prompts, the leakage report
loradiv/      data, train, generate, logprobs, reward, diversity, evaluate, smoke, fallback, timing, utils, stats
loradiv/analysis/  metric selection, pilot check, matched-KL comparison, length check, further analyses, figures
slurm/        sbatch scripts for the GAIVI cluster (node GPU52, RTX A6000)
tests/        unit tests (CPU)
analysis/     write-once analysis outputs: CSV tables, report.md, figures, inputs.txt (which runs and settings)
write_up/semester/  results and failure analysis write-ups
```

## Install

Three environments. Python 3.11 in all of them.

| Environment | For | Install |
|---|---|---|
| CPU | tests, analyses, figures | `pip install -r requirements-cpu.txt` |
| `lora-div` (GPU) | training, log-probs, rewards, embeddings, HF generation | `pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu126` |
| `lora-div-vllm-cu129` (GPU) | vLLM generation, called as a child process | see the header of `requirements-vllm.lock` |

The GPU environments were built on GAIVI (driver 565.57.01). Without vLLM, set `generation.backend: hf` (or pass
`--backend hf` to the smoke test and the fallback); every stage then runs in `lora-div` alone.

Environment variables (no paths are hard-coded in the Python code):

| Variable | Meaning |
|---|---|
| `LORADIV_RUNS_DIR` | where run directories are written (default `runs/`, git-ignored) |
| `LORADIV_VLLM_PYTHON` | Python interpreter of the vLLM environment, if separate |
| `HF_HOME` | Hugging Face cache |

## Quick checks

| Command | What it does | Time |
|---|---|---|
| `make test` | 114 unit tests | under 15 s on a CPU |
| `make smoke` | the real pipeline at tiny scale: 64 pairs, LoRA r=4, 8 steps, 2 checkpoints, 5 prompts x 4 samples, small reward model | 189 s on one A6000 |
| `make fallback` | reduced-scale study: step 0, LoRA r=4 and full fine-tuning on 1,000 pairs for 1 epoch, 4 checkpoints each, 50 prompts x 8 samples, small reward model, then the matched-KL analysis | 24.7 min on one A6000 |
| `make figures` | the three presentation figures from the committed analysis CSVs | seconds on a CPU |

On GAIVI, run the GPU checks as jobs: `sbatch slurm/smoke.sbatch`, `sbatch slurm/fallback.sbatch`. Each writes a
report with pass/fail checks (`smoke_report.json`, `fallback_report.json`) to a new timestamped folder.

## Data files

Committed in `data/` and hashed into every run's `provenance.json`:

| File | Content | Made by |
|---|---|---|
| `train_subset_ids.json`, `val_ids.json` | 10k training pairs and 500 disjoint validation pairs (data seed 1234) | `python -m loradiv.data subsets --config configs/base.yaml` |
| `uf_eval_candidates.jsonl` | 400 keyword-filtered UltraFeedback candidates with the manual accept/reject decision | `loradiv.data candidates`, then `loradiv.data extend` |
| `eval_prompts.jsonl` | 200 evaluation prompts (100 NoveltyBench curated, 100 accepted UltraFeedback) | `python -m loradiv.data finalize --config configs/base.yaml` |
| `leakage_report.json` | exact and embedding near-duplicate check of eval prompts against training prompts | `python -m loradiv.data leakage --config configs/base.yaml` |
| `fallback_eval_prompts.jsonl` | every 4th eval prompt (25 + 25) | `python -m loradiv.fallback --write-prompts` |

The data commands refuse to overwrite existing files.

## Reproducing the study on GAIVI

Every run records the git commit, the resolved config, package versions and data hashes; run directories are
write-once and every job resumes from its latest checkpoint after preemption. Order (one A6000 per run):

| Step | Command | Runs |
|---|---|---|
| 1. Step-0 reference evaluation | `sbatch slurm/step0.sbatch` | `ref_a4f963` |
| 2. LR tuning (25%-length runs, 3 LRs per arm) | `sbatch slurm/lr_tuning.sbatch`, then `sbatch slurm/lr_tuning_ext.sbatch` | 18 |
| 3. Pilot (r=4, r=64, full fine-tuning seeds 0 to 2) | `sbatch --array=0-4%4 slurm/train_eval.sbatch configs/semester/pilot_runs.txt` | 5 |
| 4. Pilot go/no-go report | `sbatch --dependency=afterok:<pilot job> slurm/pilot_check.sbatch` | |
| 5. Main sweep, remaining runs | `sbatch --array=0-9%4 slurm/train_eval.sbatch configs/semester/main_rest_runs.txt` | 10 |
| 6. Ablation LR tuning | `sbatch slurm/lr_tuning_ablation.sbatch configs/semester/lr_tuning_ablation_runs.txt`, then the same with `configs/semester/lr_tuning_ablation_ext_runs.txt` and `--array=0-4` | 29 |
| 7. Ablations A1 (beta 0.05, 0.5) and A2 (placement) | `sbatch --array=0-23%4 slurm/train_eval.sbatch configs/semester/ablation_runs.txt` | 24 |

Selected learning rates (held-out DPO loss at step 157): full fine-tuning 1e-6, r=64 1e-5, r=16 3e-5, r=4 1e-4,
r=1 1e-4 (beta 0.1); they are written into each config in `configs/semester/`. A training run plus its 9
evaluations takes about 2.5 to 2.9 GPU-hours.

## Reproducing every table and figure

The run IDs behind each comparison are listed in the arms files (`configs/semester/*_arms.txt`) and in each analysis
folder's `inputs.txt`. `<runs>` is the runs directory (on GAIVI `/data/nafisazad/lora-div/runs`) and `<ref>` is
`<runs>/ref_a4f963/eval/step_0`. Every analysis refuses to overwrite its output folder.

| Output | Command |
|---|---|
| `analysis/2026-10-30_select_metric/` (primary metric, delta noise) | `python -m loradiv.analysis.select_metric --runs-dir <runs> --runs full_b0.1_s0_be13d0 full_b0.1_s1_93d2d1 full_b0.1_s2_0980e9 --reference-eval-dir <ref> --out <out>` |
| `analysis/2026-11-03_matched_kl/` (main result) | `python -m loradiv.analysis.matched_kl --runs-dir <runs> --arms configs/semester/main_arms.txt --reference-eval-dir <ref> --out <out>` |
| `analysis/2026-11-05_a1_b0.05/` | same, `--arms configs/semester/a1_b0.05_arms.txt --reference-arm full_b0.05` |
| `analysis/2026-11-05_a1_b0.5/` | same, `--arms configs/semester/a1_b0.5_arms.txt --reference-arm full_b0.5` |
| `analysis/2026-11-05_a1_frontier/` | same, `--arms configs/semester/a1_frontier_arms.txt --reference-arm full_b0.1` |
| `analysis/2026-11-05_a2/` | same, `--arms configs/semester/a2_arms.txt` |
| `analysis/2026-11-05_a2_vs_r16/` | same, `--arms configs/semester/a2_vs_r16_arms.txt --reference-arm r16` |
| `analysis/2026-11-05_length_confound/` | `python -m loradiv.analysis.length_confound --runs-dir <runs> --reference-eval-dir <ref> --out <out>` |
| `analysis/2026-11-07_promised_analyses/` | `python -m loradiv.analysis.promised_analyses --runs-dir <runs> --reference-eval-dir <ref> --out <out>` |
| `analysis/2026-11-07_metrics_report_v2/` | `python -m loradiv.analysis.metrics_report --runs-dir <runs> --reference-eval-dir <ref> --out <out>` |
| `analysis/2026-11-07_failure_analysis/` (how far each arm moves, KL decreases, embedding coverage, examples) | `python -m loradiv.analysis.failure_analysis --runs-dir <runs> --reference-eval-dir <ref> --out <out>` |
| `analysis/2026-11-05_presentation_figures/` | `make figures` (needs only the committed CSVs) |

The analyses need the evaluated run directories, which are kept on GAIVI and are not in the repository. Analysis
settings (primary metric, delta, grid, bootstrap) are in `configs/analysis.yaml`; they were fixed before the main
sweep results were read. The bootstrap seed is fixed, so a rerun reproduces the numbers.

## License

MIT (see `LICENSE`).
