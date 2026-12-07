"""Experiment bookkeeping for the handout's evaluation (sections 8 and 9):

- collect_runs / summarize: one row per processed (or failed) run, then mean, std, min, max and failure rate
  per experiment type and mode, so repeated recordings give a spread instead of a single number;
- run_batch: process a list of recordings from a plan CSV in one go;
- run_ablation: re-process one recording with fewer markers allowed (marker-density ablation);
- export_run: figures (PNG) and tables (CSV) of one run for the report.
"""
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .dataset import load_dataset, safe_name

# metric name -> path inside metrics.json, read for both "baseline" and "optimized"
KEY_METRICS = {
    "drift_m": ("closed_loop", "endpoint_drift_m"),
    "drift_per_m": ("closed_loop", "drift_per_m"),
    "path_m": ("closed_loop", "path_length_m"),
    "loop_res_m": ("loop_closure_residual", "summary", "mean"),
    "obs_spread_m": ("observation_consistency", "summary", "mean"),
    "map_rmse_m": ("marker_map", "position", "rmse"),
    "map_normal_deg": ("marker_map", "normal_angle", "mean"),
    "checkpoint_rmse_m": ("checkpoints", "summary", "rmse"),
    "ate_m": ("ate", "rmse"),
    "heading_rmse_deg": ("orientation", "heading_abs", "rmse"),
    "map_vs_prior_m": ("map_vs_prior", "position", "rmse"),
}


def _get(d, keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _experiment_of(runs_root, dataset):
    """Experiment type from the dataset's meta.json (set on import), if the dataset folder can be found."""
    for root in (Path(runs_root).parent / "data",):
        p = root / dataset / "meta.json"
        if p.exists():
            try:
                return json.loads(p.read_text()).get("experiment", "")
            except (OSError, ValueError):
                pass
    return ""


def run_row(path, runs_root, rule):
    """One table row from a run folder's metrics.json or failed.json."""
    path = Path(path)
    m = json.loads(path.read_text())
    run = str(path.parent.relative_to(runs_root))
    r = {"run": run, "dataset": m.get("dataset"), "mode": m.get("mode"),
         "experiment": m.get("experiment") or _experiment_of(runs_root, m.get("dataset", "")),
         "n_markers": len(m["marker_subset"]) if m.get("marker_subset") else None}
    if path.name == "failed.json":
        r.update({"failed": True, "fail_reason": m.get("error", "")})
        return r
    for v in ("baseline", "optimized"):
        for name, keys in KEY_METRICS.items():
            r[f"{v}_{name}"] = _get(m.get(v, {}), keys)
    fe = m.get("frontend", {})
    r["vo_frac"] = fe.get("frac_vo")
    r["imu_frac"] = fe.get("frac_imu")
    r["det_rate"] = _get(m, ("detection", "rate"))
    r["det_rate_vs_survey"] = _get(m, ("detection_vs_survey", "rate"))
    r["longest_gap_s"] = _get(m, ("marker_gaps", "longest_s"))
    r["gap_drift_m"] = _get(m, ("marker_gaps", "drift_longest_gap_m"))
    r["reloc_first_fix_s"] = _get(m, ("relocalization", "first_fix_s"))
    r["reloc_latency_s"] = _get(m, ("relocalization", "fix_latency_s"))
    r["runtime_s"] = _get(m, ("timing", "total_s"))
    r["fps"] = _get(m, ("timing", "processing_fps"))
    failed, reasons = M.is_failure({**m, "experiment": r["experiment"]}, rule)
    r["failed"] = failed
    r["fail_reason"] = "; ".join(reasons)
    return r


def collect_runs(runs_root, rule):
    runs_root = Path(runs_root)
    rows, seen = [], set()
    for p in sorted(runs_root.rglob("metrics.json")):
        rows.append(run_row(p, runs_root, rule))
        seen.add(p.parent)
    for p in sorted(runs_root.rglob("failed.json")):
        if p.parent not in seen:           # a failed attempt that was never re-run successfully
            rows.append(run_row(p, runs_root, rule))
    return pd.DataFrame(rows)


def summarize(df, group=("experiment", "mode")):
    """Mean, std, min, max per group for every numeric column, plus run count and failure rate."""
    if df.empty:
        return df
    df = df.copy()
    for g in group:
        df[g] = df[g].fillna("").replace("", "(not set)")
    num = [c for c in df.columns if c not in ("run", "dataset", "mode", "experiment", "fail_reason", "failed",
                                               "n_markers") and pd.api.types.is_numeric_dtype(df[c])]
    out = []
    for keys, sub in df.groupby(list(group), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        r = dict(zip(group, keys))
        r["n_runs"] = len(sub)
        r["n_failed"] = int(sub["failed"].fillna(False).astype(bool).sum())
        r["failure_rate"] = r["n_failed"] / len(sub)
        ok = sub[~sub["failed"].fillna(False).astype(bool)]
        for c in num:
            v = pd.to_numeric(ok[c], errors="coerce").dropna()
            if len(v) == 0:
                continue
            r[f"{c}_mean"] = v.mean()
            r[f"{c}_std"] = v.std(ddof=1) if len(v) > 1 else np.nan
            r[f"{c}_min"] = v.min()
            r[f"{c}_max"] = v.max()
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- deleting a processed run

def delete_run(run_dir, runs_root):
    """Delete one processed run folder (runs/<dataset>/<run>). Refuses anything that is not a run folder inside
    runs_root, so a recording in data/ or the calibration can never be removed this way. The dataset-level folder
    is removed too once it holds nothing else."""
    runs_root = Path(runs_root).resolve()
    rd = Path(run_dir)
    if not rd.is_absolute() and not rd.exists():
        rd = runs_root / rd
    rd = rd.resolve()
    if rd == runs_root or runs_root not in rd.parents:
        raise ValueError(f"{rd} is not inside {runs_root}: only processed runs can be deleted")
    if not rd.is_dir():
        raise FileNotFoundError(f"no run folder at {rd}")
    if not ((rd / "metrics.json").exists() or (rd / "failed.json").exists()
            or (rd / "bootstrap_diagnostics.json").exists()):
        raise ValueError(f"{rd} does not look like a run folder (no metrics.json or failed.json); not deleted")
    if any(p.name == "metrics.json" for p in rd.rglob("metrics.json") if p.parent != rd):
        raise ValueError(f"{rd} contains other runs inside it; delete those one by one")
    shutil.rmtree(rd)
    parent = rd.parent
    while parent != runs_root and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent
    return rd


# ---------------------------------------------------------------- batch processing

def _resolve(p, root):
    if p is None or (isinstance(p, float) and np.isnan(p)) or str(p).strip() == "":
        return None
    p = Path(str(p).strip())
    return p if p.is_absolute() else Path(root) / p


def run_batch(plan_csv, cfg, root, run_fn, log=print, skip_done=False):
    """Process every row of a plan CSV in order. Columns: dataset, mode, map (optional), tag (optional),
    marker_ids (optional, e.g. "0 1 2 5"), experiment (optional label; default: the one set on import). Paths are relative to the project folder. A row's map may be the
    map.json written by an earlier row (process the map-building run first). A failing row is recorded and the
    batch goes on."""
    plan = pd.read_csv(plan_csv, dtype=str, comment="#").fillna("")
    results = []
    for i, row in plan.iterrows():
        ds = _resolve(row.get("dataset"), root)
        mode = (row.get("mode") or "slam").strip()
        tag = (row.get("tag") or "").strip() or None
        mp = _resolve(row.get("map"), root)
        ids = [int(x) for x in str(row.get("marker_ids", "")).replace(",", " ").split()] or None
        exp = (row.get("experiment") or "").strip() or None
        out = Path(root) / "runs" / ds.name / safe_name(tag or mode)
        if skip_done and (out / "metrics.json").exists():
            log(f"[{i + 1}/{len(plan)}] {ds.name} {mode}: already done, skipped")
            results.append({"row": i + 1, "dataset": ds.name, "mode": mode, "status": "skipped"})
            continue
        log(f"[{i + 1}/{len(plan)}] {ds.name} {mode}" + (f" tag={tag}" if tag else "") + (f" map={mp}" if mp else ""))
        try:
            run_fn(ds, cfg, mode=mode, map_file=mp, tag=tag, marker_subset=ids, experiment=exp, log=lambda *a: None)
            results.append({"row": i + 1, "dataset": ds.name, "mode": mode, "status": "ok"})
        except Exception as e:                                       # noqa: BLE001 - keep the batch going
            log(f"    FAILED: {e}")
            out.mkdir(parents=True, exist_ok=True)
            if not (out / "failed.json").exists():
                try:
                    meta = load_dataset(ds).meta
                except Exception:                                    # noqa: BLE001
                    meta = {}
                (out / "failed.json").write_text(json.dumps({
                    "failed": True, "error": str(e), "mode": mode, "dataset": ds.name,
                    "experiment": exp or meta.get("experiment", ""), "marker_subset": ids}, indent=2))
            results.append({"row": i + 1, "dataset": ds.name, "mode": mode, "status": f"failed: {e}"})
    return pd.DataFrame(results)


# ---------------------------------------------------------------- marker-density ablation

def ablation_subsets(all_ids, counts, n_draws, keep=None, seed=0):
    """Random marker subsets of each size. 'keep' (the bootstrap marker) is always included: without it the run
    cannot start, which would measure the start condition instead of marker density."""
    rng = random.Random(seed)
    all_ids = sorted(set(all_ids))
    subsets = []
    for n in counts:
        n = min(n, len(all_ids))
        pool = [m for m in all_ids if m != keep]
        draws, tries = set(), 0
        while len(draws) < n_draws and tries < 200:
            tries += 1
            pick = rng.sample(pool, n - 1 if keep is not None else n)
            sub = tuple(sorted(pick + ([keep] if keep is not None else [])))
            draws.add(sub)
            if n == len(all_ids):
                break
        subsets += [(n, j, list(s)) for j, s in enumerate(sorted(draws))]
    return subsets


def run_ablation(dataset, cfg, root, run_fn, counts, n_draws=3, mode=None, map_file=None, seed=0, log=print):
    """Re-process one recording with only some markers allowed. Uses anchor mode when a tape survey exists
    (results in the room frame, so checkpoint error needs no alignment, which fewer than 3 markers could not
    give), slam mode otherwise."""
    ds = load_dataset(dataset)
    root = Path(root)
    surveyed = None
    for p in (ds.root / "markers_surveyed.json", root / "room" / "markers_surveyed.json"):
        if p.exists():
            surveyed = p
            break
    mode = mode or ("anchor" if surveyed else "slam")
    # which markers exist in this recording, and which one started it: from the full run, if there is one
    full = root / "runs" / ds.root.name / mode / "metrics.json"
    if not full.exists():
        log(f"processing the full run first ({mode}, all markers)")
        run_fn(ds.root, cfg, mode=mode, map_file=map_file or (surveyed if mode == "anchor" else None),
               log=lambda *a: None)
    met = json.loads(full.read_text())
    obs = pd.read_csv(full.parent / "observations.csv")
    all_ids = sorted(int(m) for m in obs.marker_id.unique())
    keep = _get(met, ("bootstrap", "marker_id"))
    keep = int(keep) if keep is not None else None
    rows = []
    for n, j, ids in ablation_subsets(all_ids, counts, n_draws, keep, seed):
        tag = f"ablation_{mode}_n{n}_d{j}"
        log(f"{n} markers {ids} -> {tag}")
        try:
            run_fn(ds.root, cfg, mode=mode, map_file=map_file or (surveyed if mode == "anchor" else None),
                   tag=tag, marker_subset=ids, log=lambda *a: None)
            m = json.loads((root / "runs" / ds.root.name / tag / "metrics.json").read_text())
            r = {"n_markers": n, "draw": j, "ids": " ".join(map(str, ids)), "failed": False}
            for name, keys in KEY_METRICS.items():
                r[name] = _get(m.get("optimized", {}), keys)
            r["vo_frac"] = m["frontend"].get("frac_vo")
            r["longest_gap_s"] = _get(m, ("marker_gaps", "longest_s"))
        except Exception as e:                                       # noqa: BLE001
            log(f"    failed: {e}")
            r = {"n_markers": n, "draw": j, "ids": " ".join(map(str, ids)), "failed": True, "error": str(e)}
        rows.append(r)
    df = pd.DataFrame(rows)
    out = root / "runs" / ds.root.name / f"ablation_{mode}.csv"
    df.to_csv(out, index=False)
    return df, out


# ---------------------------------------------------------------- figures and tables for the report

def export_run(run_dir, out_dir=None, surveyed=None):
    """Writes into <run>/report/: top_down.png, gaps.png (if any marker-free stretch), checkpoints.png
    (if checkpoints were evaluated) and metrics_table.csv (baseline vs with markers)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("export needs matplotlib: pip install matplotlib") from e
    rd = Path(run_dir)
    out = Path(out_dir) if out_dir else rd / "report"
    out.mkdir(parents=True, exist_ok=True)
    met = json.loads((rd / "metrics.json").read_text())
    written = []

    rows = [("Start-to-end distance [m]", KEY_METRICS["drift_m"]),
            ("Start-to-end distance per metre", KEY_METRICS["drift_per_m"]),
            ("Path length [m]", KEY_METRICS["path_m"]),
            ("Loop-closure residual, mean [m]", KEY_METRICS["loop_res_m"]),
            ("Marker re-observation spread [m]", KEY_METRICS["obs_spread_m"]),
            ("Marker position RMSE vs tape [m]", KEY_METRICS["map_rmse_m"]),
            ("Marker normal error, mean [deg]", KEY_METRICS["map_normal_deg"]),
            ("Checkpoint XY RMSE [m]", KEY_METRICS["checkpoint_rmse_m"]),
            ("Trajectory RMSE vs ground truth [m]", KEY_METRICS["ate_m"]),
            ("Heading RMSE [deg]", KEY_METRICS["heading_rmse_deg"]),
            ("Markers vs loaded map RMSE [m]", KEY_METRICS["map_vs_prior_m"])]
    tab = pd.DataFrame([(n, _get(met["baseline"], k), _get(met["optimized"], k)) for n, k in rows],
                       columns=["metric", "baseline (VO + gyro)", "with marker constraints"])
    tab = tab.dropna(subset=tab.columns[1:], how="all")
    extra = [("Visual tracking [%]", 100 * met["frontend"]["frac_vo"]),
             ("Inertial fallback [%]", 100 * met["frontend"]["frac_imu"]),
             ("Detection rate (vs estimated map)", _get(met, ("detection", "rate"))),
             ("Detection rate (vs tape survey)", _get(met, ("detection_vs_survey", "rate"))),
             ("Longest marker-free stretch [s]", _get(met, ("marker_gaps", "longest_s"))),
             ("Front-end drift over it [m]", _get(met, ("marker_gaps", "drift_longest_gap_m"))),
             ("Relocalisation: first fix [s]", _get(met, ("relocalization", "first_fix_s"))),
             ("Relocalisation: latency after mapped marker in view [s]", _get(met, ("relocalization", "fix_latency_s"))),
             ("Processing rate [fps]", _get(met, ("timing", "processing_fps"))),
             ("Runtime [s]", _get(met, ("timing", "total_s")))]
    tab = pd.concat([tab, pd.DataFrame([(n, None, v) for n, v in extra if v is not None], columns=tab.columns)])
    tab.to_csv(out / "metrics_table.csv", index=False)
    written.append(out / "metrics_table.csv")

    # top-down view, in the room frame when possible
    def load_xy(name):
        df = pd.read_csv(rd / f"trajectory_{name}.csv")
        return df
    T = np.eye(4)
    al = _get(met, ("optimized", "marker_map", "alignment"))
    if met.get("frame") != "room" and al:
        T[:3, :3], T[:3, 3] = np.array(al["R"]), np.array(al["t"])
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, style in (("baseline", dict(color="0.55", ls="--", lw=1)), ("optimized", dict(color="C0", lw=1.4))):
        df = load_xy(name)
        P = df[["x", "y", "z"]].values @ T[:3, :3].T + T[:3, 3]
        ax.plot(P[:, 0], P[:, 1], label={"baseline": "VO + gyro only", "optimized": "with marker constraints"}[name],
                **style)
    mp = json.loads((rd / "map.json").read_text())
    for mid, d in mp["markers"].items():
        p = np.array(d["T_WM"])[:3, 3] if "T_WM" in d else np.array(d["position"])
        p = T[:3, :3] @ p + T[:3, 3]
        ax.plot(p[0], p[1], "s", color="C0", ms=6)
        ax.annotate(mid, (p[0], p[1]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    if surveyed:
        for mid, Ts in surveyed.items():
            ax.plot(Ts[0, 3], Ts[1, 3], "x", color="C3", ms=7)
        ax.plot([], [], "x", color="C3", label="tape survey")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    ax.set_title(f"{met['dataset']} ({met['mode']})" + (", room frame" if (met.get("frame") == "room" or al) else ""))
    fig.tight_layout()
    fig.savefig(out / "top_down.png", dpi=160)
    plt.close(fig)
    written.append(out / "top_down.png")

    gaps = _get(met, ("marker_gaps", "gaps")) or []
    if gaps:
        fig, ax = plt.subplots(figsize=(6.5, 3))
        x = np.arange(len(gaps))
        ax.bar(x, [g["frontend_drift_m"] for g in gaps], color="0.55")
        ax.set_xticks(x, [f"{g['t_start_s']:.0f}-{g['t_end_s']:.0f} s\n({g['duration_s']:.1f} s)" for g in gaps],
                      fontsize=7)
        ax.set_ylabel("front-end drift corrected\nat re-acquisition [m]")
        ax.set_title("Marker-free stretches")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "gaps.png", dpi=160)
        plt.close(fig)
        written.append(out / "gaps.png")
        pd.DataFrame(gaps).to_csv(out / "gaps.csv", index=False)
        written.append(out / "gaps.csv")

    cps = {n: _get(met, (n, "checkpoints", "per_checkpoint_xy_m")) for n in ("baseline", "optimized")}
    if cps["optimized"]:
        ids = list(cps["optimized"])
        x = np.arange(len(ids))
        fig, ax = plt.subplots(figsize=(6.5, 3))
        w = 0.4
        if cps["baseline"]:
            ax.bar(x - w / 2, [cps["baseline"].get(i, np.nan) for i in ids], w, color="0.6", label="VO + gyro only")
        ax.bar(x + w / 2, [cps["optimized"][i] for i in ids], w, color="C0", label="with marker constraints")
        ax.set_xticks(x, ids, fontsize=8)
        ax.set_ylabel("XY error [m]")
        ax.set_title("Error at floor checkpoints")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "checkpoints.png", dpi=160)
        plt.close(fig)
        written.append(out / "checkpoints.png")
    return written


def plot_ablation(df, out_png, metric="checkpoint_rmse_m", label="checkpoint XY RMSE [m]"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = df[~df["failed"].astype(bool)] if "failed" in df else df
    if metric not in ok or ok[metric].dropna().empty:
        metric, label = "drift_m", "start-to-end distance [m]"
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(ok["n_markers"], ok[metric], "o", color="C0", alpha=0.5)
    g = ok.groupby("n_markers")[metric].median()
    ax.plot(g.index, g.values, "-", color="C0", label="median")
    fail = df[df["failed"].astype(bool)] if "failed" in df else df.iloc[0:0]
    if len(fail):
        ax.plot(fail["n_markers"], [ax.get_ylim()[1]] * len(fail), "x", color="C3", label="run failed")
    ax.set_xlabel("markers used")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png
