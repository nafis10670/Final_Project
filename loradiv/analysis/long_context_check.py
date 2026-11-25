"""Matched-KL test with long-context embeddings (D52; robustness check, the primary metric stays cosine_distance_v1).

Inputs: the per-prompt outputs of loradiv.long_context (copied to the Mac), plus KL from the original runs.
Two phases, so that the margin is fixed before any LoRA run is read (the D8 and D38 order):

  1. margin:   reads only step 0 and the full fine-tuning runs of the "main" comparison.
               drop = step-0 value minus the full fine-tuning seed mean at the final step (cosine_distance_<key>);
               delta_<key> = 0.20 * drop (the D38 rule). Writes margin.json and step0.csv into --out.
       python -m loradiv.analysis.long_context_check margin --key gte --lc-root backups/gaivi/long_context \
           --runs-dir backups/gaivi/runs --reference-eval-dir backups/gaivi/runs/ref_a4f963/eval/step_0 \
           --out analysis/<date>_long_context_gte
  2. compare:  needs margin.json in --out. For every comparison in the comparisons file: matched_kl.compare on
               the KL axis for cosine_distance_<key> (verdict against delta_<key>) and vendi_<key>, and on the
               per-token KL axis for cosine_distance_<key>; same bootstrap settings as the analysis config. The
               cosine_distance_v1 D from the earlier folder is shown next to it. Writes summary.csv, report.md,
               figures/forest.{pdf,png}.
       python -m loradiv.analysis.long_context_check compare --key gte ... (same arguments)

Tests: tests/test_long_context.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.analysis.length_confound import DEFAULT_COMPARISONS, read_comparisons
from loradiv.analysis.matched_kl import check_arm_label, compare, load_run, read_arms, verdict
from loradiv.utils import atomic_write_json, atomic_write_text

MARGIN_SHARE = 0.20                   # D38: delta = 20% of the full fine-tuning drop


def read_lc_step(lc_root, key, run_id, step):
    """Per-prompt long-context metrics of one checkpoint, indexed by prompt_id."""
    path = Path(lc_root) / key / run_id / f"step_{step}" / "metrics_per_prompt.parquet"
    return pd.read_parquet(path).set_index("prompt_id").sort_index()


def load_lc_run(runs_dir, lc_root, key, run_id, ref, ref_lc):
    """matched_kl-style run arrays: KL axes from the original outputs, long-context metrics from lc_root."""
    run = load_run(Path(runs_dir) / run_id, ref, columns=["kl", "kl_per_token"])
    frames = [ref_lc] + [read_lc_step(lc_root, key, run_id, s) for s in run["steps"][1:]]
    for f in frames:
        assert list(f.index) == list(ref.index), f"{run_id}: long-context prompt set differs from step 0"
    for col in (f"cosine_distance_{key}", f"vendi_{key}"):
        run[col] = np.stack([f[col].to_numpy(dtype=float) for f in frames])
    run["n_over_max"] = int(sum(f["n_over_max"].sum() for f in frames[1:]))
    return run


def drop_and_margin(full_runs, metric):
    """Full fine-tuning drop (step 0 minus the final-step seed mean) and delta = MARGIN_SHARE * drop."""
    step0 = float(np.nanmean(full_runs[0][metric][0]))
    final = float(np.mean([np.nanmean(r[metric][-1]) for r in full_runs]))
    return step0 - final, MARGIN_SHARE * (step0 - final)


def load_context(args):
    settings = yaml.safe_load(Path(args.analysis_config).read_text())
    ref = pd.read_parquet(Path(args.reference_eval_dir) / "metrics_per_prompt.parquet").set_index("prompt_id").sort_index()
    ref_run_id = Path(args.reference_eval_dir).parents[1].name
    ref_lc = read_lc_step(args.lc_root, args.key, ref_run_id, 0)
    return settings, ref, ref_lc


def phase_margin(args):
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    settings, ref, ref_lc = load_context(args)
    main_name, arms_file, reference, _ = next(c for c in read_comparisons(args.comparisons) if c[0] == "main")
    full_runs = []
    for arm, run_id in read_arms(arms_file):
        if arm != reference:
            continue                                  # never read a LoRA run in this phase
        check_arm_label(arm, yaml.safe_load((Path(args.runs_dir) / run_id / "config.yaml").read_text()), None)
        full_runs.append(load_lc_run(args.runs_dir, args.lc_root, args.key, run_id, ref, ref_lc))
    metric = f"cosine_distance_{args.key}"
    drop, delta = drop_and_margin(full_runs, metric)
    v1_drop, _ = drop_and_margin([load_run(Path(args.runs_dir) / r, ref, columns=["cosine_distance_v1"])
                                  for a, r in read_arms(arms_file) if a == reference], "cosine_distance_v1")
    out.mkdir(parents=True)
    margin = {"key": args.key, "metric": metric, "drop": drop, "delta": delta, "share": MARGIN_SHARE,
              "step0_mean": float(ref_lc[metric].mean()), "full_runs": len(full_runs),
              "v1_drop": v1_drop, "v1_step0_mean": float(ref["cosine_distance_v1"].mean()),
              "step0_n_over_max": int(ref_lc["n_over_max"].sum()), "settings_from": args.analysis_config}
    atomic_write_json(out / "margin.json", margin)
    print(json.dumps(margin, indent=2))


def phase_compare(args):
    out = Path(args.out)
    margin = json.loads((out / "margin.json").read_text())
    if (out / "summary.csv").exists():
        raise SystemExit(f"{out}/summary.csv exists; analysis outputs are write-once")
    assert margin["key"] == args.key
    settings, ref, ref_lc = load_context(args)
    delta, key = margin["delta"], args.key
    comparisons = read_comparisons(args.comparisons)
    cache, rows = {}, []
    for name, arms_file, reference, earlier in comparisons:
        by_arm = {}
        for arm, run_id in read_arms(arms_file):
            check_arm_label(arm, yaml.safe_load((Path(args.runs_dir) / run_id / "config.yaml").read_text()), delta)
            if run_id not in cache:
                cache[run_id] = load_lc_run(args.runs_dir, args.lc_root, key, run_id, ref, ref_lc)
            by_arm.setdefault(arm, []).append(cache[run_id])
        v1 = pd.read_csv(Path(earlier) / "summary.csv")
        v1 = v1[(v1["axis"] == "kl") & (v1["metric"] == "cosine_distance_v1")].set_index("arm")
        for arm in [a for a in by_arm if a != reference]:
            for axis, metric in (("kl", f"cosine_distance_{key}"), ("kl", f"vendi_{key}"),
                                 ("kl_per_token", f"cosine_distance_{key}")):
                s, _ = compare(by_arm[arm], by_arm[reference], axis, metric, settings["grid_points"],
                               settings["bootstrap"]["n_resamples"], settings["bootstrap"]["seed"],
                               settings["interval_level"], settings["prompt_resampling"])
                primary = axis == "kl" and metric == f"cosine_distance_{key}"
                s.update(comparison=name, arm=arm, reference=reference,
                         verdict=verdict(s["lo"], s["hi"], delta) if primary else "exploratory",
                         min_margin_share=max(abs(s["lo"]), abs(s["hi"])) / margin["drop"] if primary else np.nan,
                         D_v1=v1.loc[arm, "D"] if primary else np.nan, lo_v1=v1.loc[arm, "lo"] if primary else np.nan,
                         hi_v1=v1.loc[arm, "hi"] if primary else np.nan)
                rows.append(s)
    summary = pd.DataFrame(rows)
    first = ["comparison", "arm", "reference", "axis", "metric"]
    summary = summary[first + [c for c in summary.columns if c not in first]]
    summary.to_csv(out / "summary.csv", index=False)
    (out / "figures").mkdir(exist_ok=True)
    forest(summary, key, margin, out / "figures", args.label)
    n_over = sum(r["n_over_max"] for r in cache.values())
    text = report(summary, key, margin, settings, args.label, n_over)
    atomic_write_text(out / "report.md", text)
    (out / "inputs.txt").write_text(f"lc_root: {args.lc_root}\nruns_dir: {args.runs_dir}\n"
                                    f"reference_eval_dir: {args.reference_eval_dir}\n"
                                    f"analysis_config: {args.analysis_config}\ncomparisons: {args.comparisons}\n")
    print(text)


def report(summary, key, margin, settings, label, n_over):
    p = summary[(summary["axis"] == "kl") & (summary["metric"] == f"cosine_distance_{key}")]
    lines = [f"# Matched-KL test with long-context embeddings: {key} ({label})", "",
             f"Embedding model key {key}; delta_{key} = {margin['delta']:.4f} (20% of the full fine-tuning drop "
             f"{margin['drop']:.4f}, fixed in phase 1 from step 0 and the full fine-tuning runs only). Step-0 mean "
             f"{margin['step0_mean']:.4f} (cosine_distance_v1: {margin['v1_step0_mean']:.4f}, drop "
             f"{margin['v1_drop']:.4f}). {settings['bootstrap']['n_resamples']} hierarchical bootstrap resamples, "
             f"shared prompt draws, {settings['interval_level']} interval. Responses longer than the model's "
             f"max_seq_length in the compared runs: {n_over} (step 0: {margin['step0_n_over_max']}).", "",
             f"## cosine_distance_{key} on the KL axis, next to cosine_distance_v1", "",
             "| comparison | arm | reference | D | 90% interval | verdict | min margin, % of drop | D v1 | interval v1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in p.iterrows():
        lines.append(f"| {r['comparison']} | {r['arm']} | {r['reference']} | {r['D']:+.4f} | [{r['lo']:+.4f}, "
                     f"{r['hi']:+.4f}] | {r['verdict']} | {100 * r['min_margin_share']:.1f}% | {r['D_v1']:+.4f} | "
                     f"[{r['lo_v1']:+.4f}, {r['hi_v1']:+.4f}] |")
    lines += ["", "## Exploratory: Vendi on the KL axis, cosine distance on the per-token KL axis", "",
              "| comparison | arm | axis | metric | D | 90% interval |", "|---|---|---|---|---|---|"]
    for _, r in summary[summary["verdict"] == "exploratory"].iterrows():
        lines.append(f"| {r['comparison']} | {r['arm']} | {r['axis']} | {r['metric']} | {r['D']:+.4f} | "
                     f"[{r['lo']:+.4f}, {r['hi']:+.4f}] |")
    return "\n".join(lines) + "\n"


# Validated pair from presentation_figures.py; marker shape repeats the identity.
BLUE, ORANGE, MUTED, BAND = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"


def forest(summary, key, margin, out_dir, label):
    """D as a share of each metric's own full fine-tuning drop: v1 (384 tokens) against the long-context model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = summary[(summary["axis"] == "kl") & (summary["metric"] == f"cosine_distance_{key}")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(p) + 1.6))
    ax.axvspan(-20, 20, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, r in p.iterrows():
        for dy, cols, drop, color, marker, lab in (
                (0.13, ("D_v1", "lo_v1", "hi_v1"), margin["v1_drop"], ORANGE, "o", "all-mpnet-base-v2 (384 tokens)"),
                (-0.13, ("D", "lo", "hi"), margin["drop"], BLUE, "s", f"{key} (full response)")):
            d, lo, hi = (100 * r[c] / drop for c in cols)
            ax.plot([lo, hi], [-i + dy] * 2, color=color, lw=2, zorder=2)
            ax.plot(d, -i + dy, marker, color=color, ms=6, mec="white", mew=1, zorder=3, label=lab if i == 0 else None)
    ax.set_yticks(-p.index)
    ax.set_yticklabels([f"{c}: {a} vs {ref}" for c, a, ref in zip(p["comparison"], p["arm"], p["reference"])])
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="x", color=BAND, lw=0.6)
    ax.set_xlabel("D as % of the full fine-tuning drop of the same metric; gray band: the 20% margin", fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, -0.9 / (0.42 * len(p) + 1.6)))
    ax.set_title(f"{label}: matched-KL D with truncated (v1) and full-response ({key}) embeddings\n"
                 "(90% hierarchical bootstrap intervals, 3 seeds per arm)", fontsize=10, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"forest.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["margin", "compare"])
    parser.add_argument("--key", required=True)
    parser.add_argument("--lc-root", required=True)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--reference-eval-dir", required=True)
    parser.add_argument("--analysis-config", default="configs/analysis.yaml")
    parser.add_argument("--comparisons", default=DEFAULT_COMPARISONS)
    parser.add_argument("--label", default="Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    phase_margin(args) if args.phase == "margin" else phase_compare(args)


if __name__ == "__main__":
    main()
