"""Matched-KL and matched-reward comparison (CLAUDE.md Section 5.5, items 1, 2, 5 and 6; D33).

Command line (needs NumPy, pandas, PyYAML, and matplotlib for the figures):
    python -m loradiv.analysis.matched_kl --runs-dir <runs_dir> --arms configs/semester/main_arms.txt \
        --reference-eval-dir <runs_dir>/ref_a4f963/eval/step_0 --analysis-config configs/analysis.yaml \
        --out analysis/<date>_matched_kl

--arms lists one run per line as "<arm> <run_id>". The arm named by `reference_arm` in the analysis config
(full fine-tuning), or by --reference-arm, is the reference; every other arm is compared with it. While `delta` is null in the
analysis config, the script refuses to load any LoRA run (Section 5.5: delta is fixed before the results).

--checkpoints standard (the default) uses only the standard checkpoints of each run (D31). Runs with extra
checkpoints (training.extra_checkpoints, the 7B runs, P65) also allow --checkpoints all: a robustness check of the
interpolation, labelled as such in the outputs, never the primary verdict. For every other run the two are the same.

Method, for one metric, one x-axis (KL or win rate), and one comparison (an arm against the reference):
  1. Each run's curve is its points (mean x, mean metric over prompts) at step 0 (the reference
     evaluation) and at every standard checkpoint (or every saved one, with --checkpoints all), in step order.
  2. The grid has `grid_points` values from the step-0 x value to the comparison's shared reach: the
     smallest largest-x over the runs of both arms. Nothing beyond it is used: no extrapolation.
  3. Each run's curve is interpolated linearly onto the grid between consecutive checkpoints. Where the
     curve passes a grid value more than once, the first crossing in step order is used (D33).
  4. An arm's curve is the mean over its seeds. D = mean over the grid of (arm curve - reference curve) (D33).
  5. Hierarchical bootstrap: in each resample, for each arm, draw seeds with replacement, then prompts with
     replacement (the same prompts at every step of a run, step 0 included), and redo steps 1, 3 and 4 on
     the fixed grid. `prompt_resampling` in the analysis config sets how prompts are drawn: "per_seed" draws
     them separately for each drawn seed (CLAUDE.md Section 5.5 as written); "shared" draws them once per
     resample for every run of both arms, which keeps the pairing by prompt (all runs use the same prompts).
     Grid points that a resampled curve does not reach are left out of that resample (no extrapolation);
     the number of such resamples and the share of dropped grid points are reported.
  6. Verdict (primary metric on the KL axis only): H0 supported if the interval lies inside [-delta, +delta];
     H1 if it lies entirely beyond one of the margins; otherwise inconclusive. Other metrics and the
     win-rate axis are exploratory.

Outputs in --out: summary.csv, diff_curves.csv, run_curves.csv, report.md, and figures/*.pdf and *.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.train import planned_steps
from loradiv.utils import atomic_write_text

METRICS = ["cosine_distance_v1", "vendi_v1", "ead_v1", "distinct1_v1", "distinct2_v1"]
AXES = {"kl": "KL from the reference (nats)", "win_rate": "Win rate against the reference"}


# ---------------------------------------------------------------- curves

def interpolate_first_crossing(x, y, grid):
    """y at each grid value along the piecewise-linear path (x[k], y[k]) in step order.

    The first segment (in step order) that contains a grid value is used. Grid values the path never
    reaches are NaN: no extrapolation.
    """
    x, y, grid = np.asarray(x, float), np.asarray(y, float), np.asarray(grid, float)
    x0, x1, y0, y1 = x[:-1], x[1:], y[:-1], y[1:]
    inside = (grid[:, None] >= np.minimum(x0, x1)) & (grid[:, None] <= np.maximum(x0, x1))
    first = inside.argmax(axis=1)                  # index of the first segment containing each grid value
    dx = x1[first] - x0[first]
    t = np.where(dx != 0, (grid - x0[first]) / np.where(dx != 0, dx, 1.0), 0.0)
    values = y0[first] + t * (y1[first] - y0[first])
    return np.where(inside.any(axis=1), values, np.nan)


def arm_curve(runs, axis, metric, grid, rng=None, shared_prompts=None):
    """Mean over seeds of each run's curve on the grid. With `rng`, seeds and then prompts are resampled;
    `shared_prompts`, if given, is the prompt draw used for every run instead of a new draw per seed.

    Each run is a dict of (n_steps, n_prompts) arrays, step 0 first. NaN where any seed misses a grid value.
    """
    picks = range(len(runs)) if rng is None else rng.integers(0, len(runs), size=len(runs))
    curves = []
    for i in picks:
        x, y = runs[i][axis], runs[i][metric]
        if rng is not None:
            prompts = shared_prompts if shared_prompts is not None else rng.integers(0, x.shape[1], size=x.shape[1])
            x, y = x[:, prompts], y[:, prompts]
        # nanmean: a prompt can lack a metric value (distinct-2 with no 2-grams); evaluate.py skips it the same way.
        curves.append(interpolate_first_crossing(x.mean(axis=1), np.nanmean(y, axis=1), grid))
    return np.mean(curves, axis=0)


def shared_grid(runs, axis, n_points):
    """Grid from the step-0 x value to the smallest largest-x over `runs` (the shared reach)."""
    start = runs[0][axis][0].mean()
    reach = min(r[axis].mean(axis=1).max() for r in runs)
    return np.linspace(start, reach, n_points)


def verdict(lo, hi, delta):
    """Equivalence-test verdict for an interval [lo, hi] and margin delta (Section 5.5, item 6)."""
    if -delta <= lo and hi <= delta:
        return "H0 supported (equivalent)"
    if lo > delta or hi < -delta:
        return "H1 (meaningful difference)"
    return "inconclusive"


def compare(arm_runs, ref_runs, axis, metric, n_points, n_resamples, seed, level, prompt_resampling="per_seed"):
    """D and its hierarchical bootstrap interval for one arm against the reference, plus the curves."""
    assert prompt_resampling in ("per_seed", "shared")
    grid = shared_grid(arm_runs + ref_runs, axis, n_points)
    arm, ref = arm_curve(arm_runs, axis, metric, grid), arm_curve(ref_runs, axis, metric, grid)
    rng = np.random.default_rng(seed)
    n_prompts = ref_runs[0][axis].shape[1]
    diffs = []
    for _ in range(n_resamples):
        shared = rng.integers(0, n_prompts, size=n_prompts) if prompt_resampling == "shared" else None
        diffs.append(arm_curve(arm_runs, axis, metric, grid, rng, shared)
                     - arm_curve(ref_runs, axis, metric, grid, rng, shared))
    diffs = np.array(diffs)
    covered = ~np.isnan(diffs).all(axis=1)
    d_boot = np.nanmean(diffs[covered], axis=1)
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(d_boot, [tail, 100 - tail])
    point_lo, point_hi = np.nanpercentile(diffs, [tail, 100 - tail], axis=0)
    summary = {"axis": axis, "metric": metric, "D": float(np.mean(arm - ref)), "se": float(d_boot.std(ddof=1)),
               "lo": float(lo), "hi": float(hi), "grid_min": float(grid[0]), "grid_max": float(grid[-1]),
               "n_resamples_partial": int(np.isnan(diffs).any(axis=1).sum()),
               "dropped_grid_fraction": float(np.isnan(diffs).mean())}
    curves = pd.DataFrame({"x": grid, "arm_curve": arm, "ref_curve": ref, "diff": arm - ref,
                           "diff_lo": point_lo, "diff_hi": point_hi})
    return summary, curves


# ---------------------------------------------------------------- reading run outputs

def read_arms(path):
    """[(arm, run_id)] from a file with one "<arm> <run_id>" pair per line."""
    pairs = [line.split() for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]
    return [(arm, run_id) for arm, run_id in pairs]


ATTN_MODULES = ["k_proj", "o_proj", "q_proj", "v_proj"]
MLP_MODULES = ["down_proj", "gate_proj", "up_proj"]


def check_arm_label(arm, cfg, delta):
    """Stop if the label does not match the run's treatment, or if a LoRA run is requested before delta is set.

    Label form: "full" or "r<rank>", then "attn" or "mlp" for a placement other than all linear layers,
    then optionally "_b<beta>" (for example "r16attn", "full_b0.05"). Every part present is checked.
    """
    t = cfg["treatment"]
    name, _, beta = arm.partition("_b")
    if beta and float(beta) != cfg["training"]["beta"]:
        raise SystemExit(f"arm {arm!r} does not match beta {cfg['training']['beta']}")
    if t["type"] == "full":
        if name != "full":
            raise SystemExit(f"arm {arm!r} names a full fine-tuning run")
        return
    if delta is None:
        raise SystemExit("delta is null in the analysis config; LoRA runs stay unread until it is set (Section 5.5)")
    modules = t["lora"].get("target_modules", "all-linear")
    placement = "" if modules == "all-linear" else "attn" if sorted(modules) == ATTN_MODULES else "mlp"
    if name != f"r{t['lora']['r']}{placement}":
        raise SystemExit(f"arm {arm!r} does not match LoRA rank {t['lora']['r']} on {modules}")


def checkpoint_steps(run_dir, checkpoints="standard"):
    """The checkpoint steps of a run that an analysis uses (P65).

    "all": every saved checkpoint. "standard": the saved checkpoints without training.extra_checkpoints. The
    standard plan is recomputed from the run's config, so an extra step that is also a standard step is kept.
    """
    if checkpoints not in ("standard", "all"):
        raise ValueError(f"checkpoints must be 'standard' or 'all', not {checkpoints!r}")
    run_dir = Path(run_dir)
    plan = json.loads((run_dir / "planned_steps.json").read_text())
    if checkpoints == "all":
        return plan["save_steps"]
    t = yaml.safe_load((run_dir / "config.yaml").read_text())["training"]
    if not t.get("extra_checkpoints"):
        return plan["save_steps"]
    standard, _, _ = planned_steps(plan["max_steps"], t["n_checkpoints"], t["stop_fraction"], t["n_early_checkpoints"])
    missing = set(standard) - set(plan["save_steps"])
    if missing:
        raise ValueError(f"{run_dir.name}: standard checkpoints {sorted(missing)} were not saved")
    return standard


def load_run(run_dir, ref, columns=None, checkpoints="standard"):
    """Per-prompt (n_steps, n_prompts) arrays of `columns` (default: the axes and metrics), step 0 (the reference)
    first, then the steps chosen by `checkpoints` (see checkpoint_steps)."""
    columns = list(AXES) + METRICS if columns is None else columns
    steps = checkpoint_steps(run_dir, checkpoints)
    frames = [ref] + [pd.read_parquet(run_dir / "eval" / f"step_{s}" / "metrics_per_prompt.parquet")
                      .set_index("prompt_id").sort_index() for s in steps]
    for f in frames[1:]:
        assert list(f.index) == list(ref.index), f"{run_dir.name}: prompt set differs from step 0"
    run = {c: np.stack([f[c].to_numpy(dtype=float) for f in frames]) for c in columns}
    run["steps"] = [0] + steps
    return run


def load_all(runs_dir, arms_file, reference_eval_dir, delta, checkpoints="standard"):
    """{arm: [run arrays]} and a long table of each run's checkpoint means (step 0 included)."""
    ref = pd.read_parquet(Path(reference_eval_dir) / "metrics_per_prompt.parquet").set_index("prompt_id").sort_index()
    pairs = read_arms(arms_file)
    for arm, run_id in pairs:                      # check every label before reading any evaluation output
        check_arm_label(arm, yaml.safe_load((Path(runs_dir) / run_id / "config.yaml").read_text()), delta)
    by_arm, rows = {}, []
    for arm, run_id in pairs:
        run = load_run(Path(runs_dir) / run_id, ref, checkpoints=checkpoints)
        by_arm.setdefault(arm, []).append(run)
        for k, step in enumerate(run["steps"]):
            rows.append({"arm": arm, "run_id": run_id, "step": step,
                         **{c: np.nanmean(run[c][k]) for c in list(AXES) + METRICS}})
    return by_arm, pd.DataFrame(rows)


# ---------------------------------------------------------------- report and figures

# Two colors per panel, checked with the dataviz palette validator (all checks pass, CVD Delta E >= 24.7).
# Line style and marker shape repeat the arm identity, so it never rests on color alone.
ARM_STYLE = dict(color="#2a78d6", ls="-", marker="o")       # the LoRA arm in each panel
REF_STYLE = dict(color="#eb6834", ls="--", marker="s")      # full fine-tuning
INK = "#4a4a48"


def plot_axis(run_curves, diff_curves, reference, axis, metric, delta, out_dir):
    """Small multiples, one column per arm. Top: each run's curve, the arm against the reference.
    Bottom: the arm-minus-reference difference on the shared grid, with its pointwise bootstrap interval."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = diff_curves[(diff_curves["axis"] == axis) & (diff_curves["metric"] == metric)]
    arms = list(dict.fromkeys(d["arm"]))
    fig, axes = plt.subplots(2, len(arms), figsize=(3.4 * len(arms), 6.4), sharex="col", sharey="row", squeeze=False)
    for col, arm in enumerate(arms):
        top, bottom = axes[0, col], axes[1, col]
        for name, style in ((reference, REF_STYLE), (arm, ARM_STYLE)):
            for i, (_, g) in enumerate(run_curves[run_curves["arm"] == name].groupby("run_id", sort=False)):
                top.plot(g[axis], g[metric], lw=1.5, ms=3.5, alpha=0.9, label=name if i == 0 else None, **style)
        g = d[d["arm"] == arm]
        top.axvline(g["x"].max(), color=INK, lw=0.8, ls=":")
        top.set_title(f"{arm} against {reference}", fontsize=10)
        top.legend(frameon=False, fontsize=8)
        bottom.fill_between(g["x"], g["diff_lo"], g["diff_hi"], color=ARM_STYLE["color"], alpha=0.18, lw=0)
        bottom.plot(g["x"], g["diff"], color=ARM_STYLE["color"], lw=2)
        bottom.axhline(0, color=INK, lw=0.8)
        if delta is not None:
            for sign in (-1, 1):
                bottom.axhline(sign * delta, color=INK, lw=0.8, ls="--")
        bottom.set_xlabel(AXES[axis])
    axes[0, 0].set_ylabel(metric)
    axes[1, 0].set_ylabel(f"Arm minus {reference}")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
    fig.suptitle(f"{metric} against {AXES[axis].lower()}\nDotted line: end of the shared range. "
                 f"Dashed lines: +/- delta.", fontsize=9)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{metric}_vs_{axis}.{ext}", dpi=200)
    plt.close(fig)


def report_markdown(summary, settings):
    lines = ["# Matched-KL and matched-reward comparison", ""]
    if settings.get("checkpoints", "standard") == "all":
        lines += ["**Robustness check: every saved checkpoint, extra ones included (P65). Not the primary verdict.**", ""]
    lines += [f"Primary metric: {settings['primary_metric']}; delta = {settings['delta']}; "
              f"interval level {settings['interval_level']}; {settings['bootstrap']['n_resamples']} hierarchical "
              f"bootstrap resamples (seed {settings['bootstrap']['seed']}, prompts drawn "
              f"{settings['prompt_resampling']}); {settings['grid_points']} grid points.", "",
              "| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r['axis']} | {r['metric']} | {r['arm']} | {r['D']:+.4f} | {r['se']:.4f} | "
                     f"[{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['grid_min']:.2f} to {r['grid_max']:.2f} | "
                     f"{r['n_resamples_partial']} | {r['verdict']} |")
    return "\n".join(lines) + "\n"


def run_analysis(runs_dir, arms_file, reference_eval_dir, settings):
    delta = settings["delta"]
    checkpoints = settings.get("checkpoints", "standard")
    label = "robustness, all checkpoints: " if checkpoints == "all" else ""   # P65: never the primary verdict
    by_arm, run_curves = load_all(runs_dir, arms_file, reference_eval_dir, delta, checkpoints)
    reference = settings["reference_arm"]
    rows, curves = [], []
    for axis in AXES:
        for metric in METRICS:
            for arm in [a for a in by_arm if a != reference]:
                s, c = compare(by_arm[arm], by_arm[reference], axis, metric, settings["grid_points"],
                               settings["bootstrap"]["n_resamples"], settings["bootstrap"]["seed"],
                               settings["interval_level"], settings["prompt_resampling"])
                primary = axis == "kl" and metric == settings["primary_metric"]
                s.update(arm=arm, n_seeds=len(by_arm[arm]),
                         verdict=(label + verdict(s["lo"], s["hi"], delta) if primary and delta is not None
                                  else "primary, delta not set" if primary else "exploratory"))
                rows.append(s)
                curves.append(c.assign(axis=axis, metric=metric, arm=arm))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True), run_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--reference-eval-dir", required=True)
    parser.add_argument("--analysis-config", default="configs/analysis.yaml")
    parser.add_argument("--reference-arm", help="arm to compare against (default: reference_arm in the config)")
    parser.add_argument("--checkpoints", choices=["standard", "all"], default="standard",
                        help="standard: the primary test (default); all: robustness check with extra checkpoints (P65)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    settings = yaml.safe_load(Path(args.analysis_config).read_text())
    if args.reference_arm:
        settings["reference_arm"] = args.reference_arm
    settings["checkpoints"] = args.checkpoints   # only the command line sets this, so the config cannot change it unseen
    summary, diff_curves, run_curves = run_analysis(args.runs_dir, args.arms, args.reference_eval_dir, settings)
    out.mkdir(parents=True)
    summary.to_csv(out / "summary.csv", index=False)
    diff_curves.to_csv(out / "diff_curves.csv", index=False)
    run_curves.to_csv(out / "run_curves.csv", index=False)
    for axis in AXES:
        for metric in METRICS:
            plot_axis(run_curves, diff_curves, settings["reference_arm"], axis, metric, settings["delta"], out / "figures")
    (out / "inputs.txt").write_text(f"runs_dir: {args.runs_dir}\narms: {args.arms}\n"
                                    f"reference_arm: {settings['reference_arm']}\n"
                                    f"reference_eval_dir: {args.reference_eval_dir}\n"
                                    f"analysis_config: {args.analysis_config}\n"
                                    f"checkpoints: {args.checkpoints} "
                                    f"(steps used: {sorted({int(s) for s in run_curves['step']})})\n\n" + Path(args.arms).read_text())
    atomic_write_text(out / "report.md", report_markdown(summary, settings))
    print(report_markdown(summary, settings))


if __name__ == "__main__":
    main()
