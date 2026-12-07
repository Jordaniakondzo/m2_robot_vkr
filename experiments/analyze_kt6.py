"""KT6 analysis: post-processing of the frozen KT5 campaign (no integration) -> 4 tables, 6 figures, metadata.

    python -m experiments.analyze_kt6 [--input-dir DIR] [--out-root DIR]

Reads the four KT5 files read-only and writes <out-root>/kt6_<UTC>/ as a new directory. Descriptive output only:
no verdicts, no thresholds. The data are synthetic simulation output, not physical measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import scipy
from scipy.integrate import simpson

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from experiments import run_kt5 as k5  # noqa: E402
from src.dataset import code_version  # noqa: E402
from src.metrics import constraint_residual, position_error  # noqa: E402
from src.model import body_speed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "kt5_20261124T044515Z"
DEFAULT_OUT_ROOT = ROOT / "results"
SOURCE_FILES = ("experiment_runs.csv", "trajectories.csv", "metrics.csv", "metadata.json")

N_RUNS, N_POINTS = 22, k5.N_POINTS
GRID_ATOL = 1e-12          # [s] recorded t vs expected uniform grid (CSV round trip is exact; this only absorbs repr)
RATIO_RTOL = 1e-12         # relative, F/m and tau/J of an equivalence pair
XCHECK_RTOL, XCHECK_ATOL = 1e-9, 1e-12   # recomputed vs historical metrics: technical comparison, not a science threshold
FIG_DPI = 200

TEXT_COLUMNS = {"run_id", "group", "factor", "solver"}
SUMMARY_COLUMNS = ["run_id", "group", "factor", "factor_value", "m", "J", "v0", "omega0", "F", "tau", "a", "alpha",
                   "x_final", "y_final", "theta_final", "v_final", "omega_final", "distance_final", "path_length",
                   "delta_theta", "expected_v_final", "expected_omega_final", "expected_theta_final",
                   "expected_path_length"]
DIAGNOSTIC_COLUMNS = ["run_id", "max_abs_r", "max_drift", "error_v", "error_omega", "error_theta", "L_num", "L_th",
                      "error_L"]
MAXIMA_COLUMNS = ["max_abs_r", "max_drift", "error_v", "error_omega", "error_theta", "error_L"]
EQUIVALENCE_COLUMNS = ["run_a", "run_b", "a", "alpha", "max_position_diff", "max_theta_diff", "max_v_diff",
                       "max_omega_diff"]
EQUIVALENCE_PAIRS = (("M_5", "F_4"), ("M_20", "F_1"), ("J_1", "TAU_0p4"))
INITIAL_KEYS = ("x0", "y0", "theta0", "v0", "omega0")
CROSS_CHECK_METRICS = [c for c in k5.METRIC_COLUMNS if c != "run_id"]
FIGURE_NAMES = ["F1_v0_trajectories.png", "F2_omega0_trajectories.png", "F3_longitudinal_dynamics.png",
                "F4_angular_dynamics.png", "F5_combined_trajectories.png", "F6_constraint_diagnostics.png"]
UNIT = {"m": "кг", "J": "кг·м²", "v0": "м/с", "omega0": "рад/с", "F": "Н", "tau": "Н·м"}
SYMBOL = {"m": "m", "J": "J", "v0": "v₀", "omega0": "ω₀", "F": "F", "tau": "τ"}


# ---------------------------------------------------------------------------------------------------- loading

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_table(path: Path, columns: list[str]) -> list[dict]:
    """CSV -> list of dicts; numeric columns become float, empty cells None. Header must match exactly."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError(f"{path.name}: unexpected columns {reader.fieldnames}, expected {columns}")
        out = []
        for line, raw in enumerate(reader, start=2):
            if None in raw:
                raise ValueError(f"{path.name} line {line}: more cells than columns")
            row = {}
            for key, cell in raw.items():
                if key in TEXT_COLUMNS:
                    row[key] = cell
                elif cell is None or cell == "":
                    row[key] = None
                else:
                    try:
                        row[key] = float(cell)
                    except ValueError:
                        raise ValueError(f"{path.name} line {line}: {key}={cell!r} is not numeric") from None
            out.append(row)
    return out


def load_campaign(input_dir) -> dict:
    """Read the four KT5 files (read-only) and their SHA-256 digests; no validation beyond file/header/number syntax."""
    d = Path(input_dir)
    missing = [n for n in SOURCE_FILES if not (d / n).is_file()]
    if missing:
        raise FileNotFoundError(f"missing source file(s) in {d.name}: {', '.join(missing)}")
    return {"dir_name": d.name,
            "sha256": {n: _sha256(d / n) for n in SOURCE_FILES},
            "configs": _read_table(d / "experiment_runs.csv", k5.EXPERIMENT_COLUMNS),
            "trajectories": _read_table(d / "trajectories.csv", k5.TRAJECTORY_COLUMNS),
            "metrics": _read_table(d / "metrics.csv", k5.METRIC_COLUMNS),
            "metadata": json.loads((d / "metadata.json").read_text(encoding="utf-8"))}


# -------------------------------------------------------------------------------------------------- validation

def _check_values(name: str, table: list[dict]) -> None:
    for row in table:
        for key, v in row.items():
            if isinstance(v, str) or (name == "configs" and key == "factor_value"):
                continue
            if v is None:
                raise ValueError(f"{name}: missing value for {key} in run {row['run_id']}")
            if not math.isfinite(v):
                raise ValueError(f"{name}: non-finite value for {key} in run {row['run_id']}: {v}")


def _duplicates(ids: list[str]) -> list[str]:
    return sorted({i for i in ids if ids.count(i) > 1})


def validate_campaign(c: dict) -> None:
    """Raise ValueError with an explicit message if the campaign deviates from the frozen KT5 design."""
    configs, trajs, metrics, meta = c["configs"], c["trajectories"], c["metrics"], c["metadata"]
    if len(configs) != N_RUNS or len(metrics) != N_RUNS:
        raise ValueError(f"expected {N_RUNS} configurations and metrics, got {len(configs)} and {len(metrics)}")
    if len(trajs) != N_RUNS * N_POINTS:
        raise ValueError(f"expected {N_RUNS * N_POINTS} trajectory rows ({N_RUNS} runs x {N_POINTS} instants), "
                         f"got {len(trajs)}")
    for name, table in (("configs", configs), ("trajectories", trajs), ("metrics", metrics)):
        _check_values(name, table)
    for row in configs:
        if row["group"] == "ofat" and row["factor_value"] is None:
            raise ValueError(f"missing factor_value for ofat run {row['run_id']}")

    for name, table in (("configurations", configs), ("metrics", metrics)):
        dup = _duplicates([r["run_id"] for r in table])
        if dup:
            raise ValueError(f"duplicate run_id in {name}: {dup}")
    ids = {r["run_id"] for r in configs}
    for name, table in (("metrics", metrics), ("trajectories", trajs)):
        other = {r["run_id"] for r in table}
        if other != ids:
            raise ValueError(f"run_id mismatch between configurations and {name}: "
                             f"only in configurations {sorted(ids - other)}, only in {name} {sorted(other - ids)}")

    keys = [(r["run_id"], r["t"]) for r in trajs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (run_id, t) keys in trajectories")
    by_run: dict[str, list[float]] = {}
    for r in trajs:
        by_run.setdefault(r["run_id"], []).append(r["t"])
    for run_id, t in by_run.items():
        if len(t) != N_POINTS:
            raise ValueError(f"{run_id}: expected {N_POINTS} instants, got {len(t)}")
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"{run_id}: time is not strictly increasing")
        if not np.allclose(t, k5.T, rtol=0, atol=GRID_ATOL):
            raise ValueError(f"{run_id}: time grid differs from the expected uniform grid 0..10 s, {N_POINTS} points")

    specs = [{**{k: r[k] for k in ("run_id", "group", "factor", "factor_value", *k5.FACTORS, *k5.FIXED)}}
             for r in configs]
    try:
        k5.validate_experiment_matrix(specs)
    except ValueError as e:
        raise ValueError(f"configurations violate the KT5 matrix: {e}") from None
    for spec, ref in zip(specs, k5.build_experiment_matrix(), strict=True):
        if spec != ref:
            raise ValueError(f"{spec['run_id']}: configuration differs from the KT5 matrix entry {ref['run_id']}")
    for r in configs:
        got = (r["t0"], r["tf"], r["n_points"], r["solver"], r["rtol"], r["atol"])
        want = (k5.T0, k5.TF, N_POINTS, k5.SOLVER["method"], k5.SOLVER["rtol"], k5.SOLVER["atol"])
        if got != want:
            raise ValueError(f"{r['run_id']}: time grid or solver settings {got} differ from KT5 {want}")

    tg, code = meta.get("time_grid", {}), meta.get("code", {})
    problems = []
    if meta.get("run_count") != N_RUNS:
        problems.append(f"run_count {meta.get('run_count')} != {N_RUNS}")
    if meta.get("groups") != k5.EXPECTED_COUNTS:
        problems.append(f"groups {meta.get('groups')} != {k5.EXPECTED_COUNTS}")
    if (tg.get("t0"), tg.get("tf"), tg.get("n_points")) != (k5.T0, k5.TF, N_POINTS):
        problems.append(f"time_grid {tg}")
    if meta.get("solver") != k5.SOLVER:
        problems.append(f"solver {meta.get('solver')}")
    if not isinstance(code.get("commit"), str) or not code["commit"]:
        problems.append("no generating commit")
    if meta.get("experiment_matrix") != k5.build_experiment_matrix():
        problems.append("experiment_matrix differs from the KT5 matrix")
    if problems:
        raise ValueError("source metadata inconsistent with the data: " + "; ".join(problems))


def group_trajectories(c: dict) -> dict[str, dict[str, np.ndarray]]:
    """{run_id: {column: array (201,)}} in configuration order; rows keep their file order."""
    cols = k5.TRAJECTORY_COLUMNS[1:]
    out = {r["run_id"]: {k: [] for k in cols} for r in c["configs"]}
    for row in c["trajectories"]:
        for k in cols:
            out[row["run_id"]][k].append(row[k])
    return {rid: {k: np.asarray(v, dtype=float) for k, v in d.items()} for rid, d in out.items()}


# -------------------------------------------------------------------------------------- derived quantities

def derive(cfg: dict, T: float) -> dict:
    """Closed-form quantities for constant F, tau on [0, T]: a = F/m, alpha = tau/J, final v, omega, theta, L_th.

    Raises ValueError if v0 + a t is not strictly positive on [0, T] (then L_th would not equal the path length).
    """
    a, alpha = cfg["F"] / cfg["m"], cfg["tau"] / cfg["J"]
    if min(cfg["v0"], cfg["v0"] + a * T) <= 0:
        raise ValueError(f"non-positive theoretical speed on [0, {T:g}] s: v0={cfg['v0']}, a={a}")
    return {"a": a, "alpha": alpha,
            "expected_v_final": cfg["v0"] + a * T,
            "expected_omega_final": cfg["omega0"] + alpha * T,
            "expected_theta_final": cfg["theta0"] + cfg["omega0"] * T + alpha * T**2 / 2,
            "expected_path_length": cfg["v0"] * T + a * T**2 / 2}


def build_analysis_rows(c: dict) -> list[dict]:
    """One merged row per run: configuration, historical KT5 metrics, KT6 theory and error_L."""
    hist = {m["run_id"]: m for m in c["metrics"]}
    rows = []
    for cfg in c["configs"]:
        m = hist[cfg["run_id"]]
        d = derive(cfg, cfg["tf"] - cfg["t0"])
        row = {**{k: cfg[k] for k in ("run_id", "group", "factor", "factor_value", "m", "J", "v0", "omega0", "F",
                                       "tau")}, "a": d["a"], "alpha": d["alpha"]}
        row.update({k: m[k] for k in ("x_final", "y_final", "theta_final", "v_final", "omega_final",
                                      "distance_final", "path_length", "delta_theta")})
        row.update({k: d[k] for k in ("expected_v_final", "expected_omega_final", "expected_theta_final",
                                      "expected_path_length")})
        row.update({k: m[k] for k in ("max_abs_r", "max_drift", "error_v", "error_omega", "error_theta")})
        row["L_num"], row["L_th"] = m["path_length"], d["expected_path_length"]
        row["error_L"] = abs(row["L_num"] - row["L_th"])
        rows.append(row)
    return rows


def build_ofat_summary(rows: list[dict]) -> list[dict]:
    return [{k: r[k] for k in SUMMARY_COLUMNS} for r in rows if r["group"] in ("reference", "ofat")]


def build_combined_summary(rows: list[dict]) -> list[dict]:
    return [{k: r[k] for k in SUMMARY_COLUMNS} for r in rows if r["group"] == "combined"]


def build_numerical_diagnostics(rows: list[dict]) -> list[dict]:
    return [{k: r[k] for k in DIAGNOSTIC_COLUMNS} for r in rows]


def find_global_maxima(diag: list[dict], columns: list[str]) -> dict[str, dict]:
    """Global maximum of each column and every run tied at it (exact comparison, before any rounding)."""
    out = {}
    for col in columns:
        top = max(r[col] for r in diag)
        out[col] = {"value": top, "run_ids": [r["run_id"] for r in diag if r[col] == top]}
    return out


def compute_equivalence_checks(series: dict, configs: list[dict]) -> list[dict]:
    """Compare the three H7 pairs on the shared recorded grid: initial conditions and F/m, tau/J must match."""
    cfg = {c["run_id"]: c for c in configs}
    out = []
    for ra, rb in EQUIVALENCE_PAIRS:
        ca, cb = cfg[ra], cfg[rb]
        if any(ca[k] != cb[k] for k in INITIAL_KEYS):
            raise ValueError(f"{ra}/{rb}: initial conditions differ")
        a_a, a_b = ca["F"] / ca["m"], cb["F"] / cb["m"]
        al_a, al_b = ca["tau"] / ca["J"], cb["tau"] / cb["J"]
        if not (math.isclose(a_a, a_b, rel_tol=RATIO_RTOL) and math.isclose(al_a, al_b, rel_tol=RATIO_RTOL)):
            raise ValueError(f"{ra}/{rb}: ratios F/m or tau/J differ ({a_a}, {a_b}; {al_a}, {al_b})")
        A, B = series[ra], series[rb]
        if not np.array_equal(A["t"], B["t"]):
            raise ValueError(f"{ra}/{rb}: time grids differ")
        pos = position_error(np.vstack([A["x"], A["y"]]), np.vstack([B["x"], B["y"]]))
        out.append({"run_a": ra, "run_b": rb, "a": a_a, "alpha": al_a, "max_position_diff": float(pos.max()),
                    "max_theta_diff": float(np.max(np.abs(A["theta"] - B["theta"]))),
                    "max_v_diff": float(np.max(np.abs(A["v"] - B["v"]))),
                    "max_omega_diff": float(np.max(np.abs(A["omega"] - B["omega"])))})
    return out


def omega_sign_change_observations(series: dict, configs: list[dict]) -> list[dict]:
    """For runs whose theoretical omega changes sign in (0, T]: t*, and what the recorded omega does around it."""
    out = []
    for cfg in configs:
        alpha = cfg["tau"] / cfg["J"]
        T = cfg["tf"] - cfg["t0"]
        if alpha == 0 or cfg["omega0"] * alpha >= 0 or not 0 < -cfg["omega0"] / alpha <= T:
            continue
        t_star = -cfg["omega0"] / alpha
        s = series[cfg["run_id"]]
        t, om = s["t"], s["omega"]
        i = int(np.argmin(np.abs(t - t_star)))
        on_grid = abs(t[i] - t_star) <= GRID_ATOL
        around = 0 < i < t.size - 1 and on_grid
        item = {"run_id": cfg["run_id"], "t_star_theory": t_star, "omega_theory_at_t_star": 0.0,
                "index_t_star": i if on_grid else None, "omega_at_t_star": float(om[i]) if on_grid else None,
                "x_at_t_star": float(s["x"][i]) if on_grid else None,
                "y_at_t_star": float(s["y"][i]) if on_grid else None}
        for tag, j in (("before", i - 1), ("at", i), ("after", i + 1)):
            item[f"t_{tag}"] = float(t[j]) if around else None
        item["omega_before"] = float(om[i - 1]) if around else None
        item["omega_after"] = float(om[i + 1]) if around else None
        item["observed_sign_change_across_t_star"] = (
            bool(np.sign(om[i - 1]) * np.sign(om[i + 1]) < 0) if around else None)
        out.append(item)
    return out


def cross_check_metrics(c: dict, series: dict) -> dict:
    """Recompute the historical KT5 metrics from trajectories.csv and report (never overwrite) divergences."""
    hist = {m["run_id"]: m for m in c["metrics"]}
    max_dev = {k: 0.0 for k in (*CROSS_CHECK_METRICS, "v_series", "r_series")}
    divergences = []
    for cfg in c["configs"]:
        s = series[cfg["run_id"]]
        X = np.vstack([s[k] for k in ("x", "y", "theta", "vx", "vy", "omega")])
        r = constraint_residual(X)
        v = body_speed(X)
        d = derive(cfg, float(s["t"][-1] - s["t"][0]))
        v_f, om_f, th_f = v[-1], s["omega"][-1], s["theta"][-1]
        new = {"x_final": X[0, -1], "y_final": X[1, -1], "theta_final": th_f, "v_final": v_f, "omega_final": om_f,
               "distance_final": math.hypot(X[0, -1] - cfg["x0"], X[1, -1] - cfg["y0"]),
               "path_length": float(simpson(np.hypot(s["vx"], s["vy"]), x=s["t"])),
               "delta_theta": th_f - cfg["theta0"], "max_abs_r": float(np.max(np.abs(r))),
               "max_drift": float(np.max(np.abs(r - r[0]))), "expected_v_final": d["expected_v_final"],
               "expected_omega_final": d["expected_omega_final"], "expected_theta_final": d["expected_theta_final"],
               "error_v": abs(v_f - d["expected_v_final"]), "error_omega": abs(om_f - d["expected_omega_final"]),
               "error_theta": abs(th_f - d["expected_theta_final"])}
        for k in CROSS_CHECK_METRICS:
            diff = abs(float(new[k]) - hist[cfg["run_id"]][k])
            max_dev[k] = max(max_dev[k], diff)
            if diff > XCHECK_ATOL + XCHECK_RTOL * abs(hist[cfg["run_id"]][k]):
                divergences.append({"run_id": cfg["run_id"], "metric": k, "recomputed": float(new[k]),
                                    "historical": hist[cfg["run_id"]][k], "abs_diff": diff})
        for key, rec, recorded in (("v_series", v, s["v"]), ("r_series", r, s["r"])):
            diff = float(np.max(np.abs(rec - recorded)))
            max_dev[key] = max(max_dev[key], diff)
            if diff > XCHECK_ATOL + XCHECK_RTOL * float(np.max(np.abs(recorded))):
                divergences.append({"run_id": cfg["run_id"], "metric": key, "recomputed": None,
                                    "historical": None, "abs_diff": diff})
    return {"tolerances": {"rtol": XCHECK_RTOL, "atol": XCHECK_ATOL}, "n_runs": len(c["configs"]),
            "n_metrics_per_run": len(CROSS_CHECK_METRICS), "series_checked": ["v_series", "r_series"],
            "max_abs_deviation": max_dev, "divergences": divergences}


def analyze_campaign(c: dict) -> dict:
    """Validate and process in memory (tables, checks, figures); nothing is written."""
    validate_campaign(c)
    series = group_trajectories(c)
    rows = build_analysis_rows(c)
    diag = build_numerical_diagnostics(rows)
    return {"series": series, "rows": rows, "ofat_summary": build_ofat_summary(rows),
            "combined_summary": build_combined_summary(rows),
            "equivalence_checks": compute_equivalence_checks(series, c["configs"]),
            "numerical_diagnostics": diag, "global_maxima": find_global_maxima(diag, MAXIMA_COLUMNS),
            "cross_check": cross_check_metrics(c, series),
            "omega_sign_changes": omega_sign_change_observations(series, c["configs"]),
            "figures": generate_figures(series, c["configs"], rows)}


# -------------------------------------------------------------------------------------------------- figures

def _label(cfg: dict) -> str:
    if cfg["group"] == "reference":
        return "REF (базовый)"
    if cfg["group"] == "combined":
        return f"{cfg['run_id']}: F = {cfg['F']:g} Н, τ = {cfg['tau']:g} Н·м"
    k = cfg["factor"]
    return f"{cfg['run_id']}: {SYMBOL[k]} = {cfg[k]:g} {UNIT[k]}"


def _colors(cfgs: list[dict]) -> dict[str, str]:
    palette = iter(plt.get_cmap("tab10").colors[:])
    return {c["run_id"]: "black" if c["group"] == "reference" else next(palette) for c in cfgs}


def _plot_paths(cfgs, series, title, marks=()):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    col = _colors(cfgs)
    for c in cfgs:
        s = series[c["run_id"]]
        ref = c["group"] == "reference"
        ax.plot(s["x"], s["y"], color=col[c["run_id"]], lw=2.6 if ref else 1.6, zorder=3 if ref else 2,
                label=_label(c))
        ax.plot(s["x"][-1], s["y"][-1], "o", color=col[c["run_id"]], ms=5, zorder=4)
    first = series[cfgs[0]["run_id"]]
    ax.plot(first["x"][0], first["y"][0], "s", color="0.4", ms=7, label="начало, t = 0")
    ax.plot([], [], "o", color="0.4", ms=5, label="конец, t = 10 с")
    for o, c in marks:
        if o["index_t_star"] is None:
            continue
        ax.plot(o["x_at_t_star"], o["y_at_t_star"], "D", mfc="none", mec=col[c["run_id"]], ms=10, mew=1.6,
                zorder=5, label=f"{c['run_id']}: ω_теор = 0 (прогноз), t* = {o['t_star_theory']:g} с")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.06)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def _plot_response(panels, series, cfgs, key, theory, ylabel, theory_label):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    byid = {c["run_id"]: c for c in cfgs}
    for ax, (title, ids) in zip(axes, panels):
        col = _colors([byid[i] for i in ids])
        for i in ids:
            c, s = byid[i], series[i]
            ref = c["group"] == "reference"
            ax.plot(s["t"], s[key], color=col[i], lw=2.6 if ref else 1.6, label=_label(c))
            ax.plot(s["t"][::10], theory(c, s["t"][::10]), "o", mfc="none", mec=col[i], ms=5, ls="none")
        ax.set_xlabel("t, с")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        h, _ = ax.get_legend_handles_labels()
        ax.legend(handles=h + [Line2D([], [], color="0.3", lw=1.6),
                               Line2D([], [], marker="o", mfc="none", mec="0.3", ls="none")],
                  labels=[_label(byid[i]) for i in ids] + ["численное решение (сплошная линия)", theory_label],
                  fontsize=8, loc="best")
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def _plot_constraint(rows):
    fig, ax = plt.subplots(figsize=(8, 8))
    r_abs = np.array([r["max_abs_r"] for r in rows])
    drift = np.array([r["max_drift"] for r in rows])
    pos = np.concatenate([r_abs[r_abs > 0], drift[drift > 0]])
    lo, hi = (pos.min(), pos.max()) if pos.size else (1e-16, 1e-9)
    has_zero = bool(np.any(r_abs == 0) or np.any(drift == 0))
    x_zero = 10 ** (math.floor(math.log10(lo)) - 1)
    y = np.arange(len(rows))
    shown = lambda v: np.where(v > 0, v, x_zero)  # noqa: E731  zeros drawn on the left edge, never replaced in data
    ax.plot(shown(r_abs), y, "o", mfc="none", mec="C0", ms=11, label="max |r(tᵢ)|")
    ax.plot(shown(drift), y, ".", color="C1", ms=7, label="max |r(tᵢ) − r(t₀)|")
    if has_zero:
        ax.plot([], [], "x", color="0.3", label="значение равно 0 (показано у левой границы)")
        zy = y[(r_abs == 0) | (drift == 0)]
        ax.plot(np.full(zy.size, x_zero), zy, "x", color="0.3", ms=9, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim((x_zero if has_zero else lo / 10) / 3, 10 ** math.ceil(math.log10(hi)))
    ax.set_yticks(y, [r["run_id"] for r in rows], fontsize=8)
    ax.invert_yaxis()
    for lab, r in zip(ax.get_yticklabels(), rows):
        if r["group"] == "reference":
            lab.set_fontweight("bold")
    ax.set_xlabel("м/с (логарифмическая шкала)")
    ax.grid(alpha=0.3, which="both", axis="x")
    n_eq = int(np.sum(r_abs == drift))
    ax.set_title(f"Невязка связи r и её дрейф на 201 записанном моменте (22 прогона); "
                 f"значения совпадают в {n_eq} из {len(rows)}", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def generate_figures(series: dict, configs: list[dict], rows: list[dict]) -> dict:
    """The six KT6 figures as open Matplotlib figures, keyed by file name; the caller saves and closes them."""
    byid = {c["run_id"]: c for c in configs}
    pick = lambda ids: [byid[i] for i in ids]  # noqa: E731
    obs = {o["run_id"]: o for o in omega_sign_change_observations(series, configs)}
    f2 = ["W0_m0p6", "W0_m0p3", "W0_0p0", "REF", "W0_0p6"]
    figs = {
        FIGURE_NAMES[0]: _plot_paths(pick(["REF", "V0_0p5", "V0_1p5", "V0_2p0"]), series,
                                     "Траектории в плоскости: изменение начальной скорости v₀ (численное решение)"),
        FIGURE_NAMES[1]: _plot_paths(pick(f2), series,
                                     "Траектории в плоскости: изменение начальной угловой скорости ω₀ (численное решение)",
                                     marks=[(obs[i], byid[i]) for i in f2 if i in obs]),
        FIGURE_NAMES[2]: _plot_response(
            [("(а) изменяется масса m", ["M_5", "REF", "M_20"]),
             ("(б) изменяется сила F", ["F_0", "F_1", "REF", "F_4"])], series, configs, "v",
            lambda c, t: c["v0"] + c["F"] / c["m"] * t, "v(t), м/с", "аналитически: v₀ + (F/m)·t (маркеры)"),
        FIGURE_NAMES[3]: _plot_response(
            [("(а) изменяется момент инерции J", ["J_1", "REF", "J_4"]),
             ("(б) изменяется момент τ", ["TAU_m0p2", "TAU_0p0", "REF", "TAU_0p4"])], series, configs, "omega",
            lambda c, t: c["omega0"] + c["tau"] / c["J"] * t, "ω(t), рад/с",
            "аналитически: ω₀ + (τ/J)·t (маркеры)"),
        FIGURE_NAMES[4]: _plot_paths(pick(["C_F0_T0", "C_F4_T0", "C_F0_T0p4", "C_F4_T0p4"]), series,
                                     "Траектории в плоскости: комбинации F и τ (численное решение)"),
        FIGURE_NAMES[5]: _plot_constraint(rows),
    }
    return figs


# ---------------------------------------------------------------------------------------------------- output

def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_output_path(out_root, input_dir=DEFAULT_INPUT) -> Path:
    """Path of a new ``kt6_<UTC>`` directory under ``out_root`` (not created). Refuses destinations inside the source."""
    root, src = Path(out_root).resolve(), Path(input_dir).resolve()
    if root == src or src in root.parents:
        raise ValueError(f"output root {out_root} is inside the source campaign directory")
    out = Path(out_root) / f"kt6_{_utc_stamp()}"
    if out.exists():
        raise FileExistsError(out)
    return out


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow({c: "" if row[c] is None else float(row[c]) if isinstance(row[c], np.floating) else row[c]
                        for c in columns})


def _portable(path) -> str:
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return "<path>"


def build_metadata(c: dict, results: dict, code: dict, files: list[str], command: str, integrity: bool) -> dict:
    src = c["metadata"]
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "KT6 processing and analysis of the KT5 experiment results (post-processing, no integration)",
        "model_version": "Baseline v1",
        "model": src["model"],
        "source_campaign": {"id": c["dir_name"], "generating_commit": src["code"]["commit"],
                            "generating_dirty": src["code"].get("dirty"), "created_utc": src.get("created_utc"),
                            "sha256": dict(c["sha256"])},
        "source_integrity_after_processing": integrity,
        "analysis_code": code,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__},
        "reproduction_command": command,
        "run_count": len(c["configs"]), "n_points_per_run": N_POINTS, "groups": dict(k5.EXPECTED_COUNTS),
        "units": {**src["units"], "a": "m/s^2", "alpha": "rad/s^2", "error_L": "m", "expected_path_length": "m",
                  "L_num": "m", "L_th": "m",
                  "max_position_diff": "m", "max_theta_diff": "rad", "max_v_diff": "m/s",
                  "max_omega_diff": "rad/s", "error_v": "m/s", "error_omega": "rad/s", "error_theta": "rad",
                  "max_abs_r": "m/s", "max_drift": "m/s"},
        "new_metrics": {
            "a": "F/m [m/s^2]", "alpha": "tau/J [rad/s^2]",
            "expected_path_length": "L_th(T) = v0*T + a*T^2/2 [m]; valid because v0 + a*t > 0 on [0, T] "
                                    "(checked per run) and r = 0 makes the planar speed equal to v",
            "L_num": "= path_length of KT5 (Simpson on the recorded grid, integrand sqrt(vx^2 + vy^2)), recomputed "
                     "from trajectories.csv in KT6 [m]",
            "L_th": "= expected_path_length = v0*T + a*T^2/2 [m]",
            "error_L": "|path_length - L_th(T)| [m]; path_length is the recorded KT5 Simpson quadrature, so error_L "
                       "mixes trajectory error and quadrature error",
            "max_position_diff": "max_i sqrt(dx^2 + dy^2) between the two runs of an H7 pair [m]",
            "max_theta_diff / max_v_diff / max_omega_diff": "max_i |difference| on the same recorded instants; "
                                                            "separate units, no mixed norm"},
        "cross_check": results["cross_check"],
        "global_maxima": results["global_maxima"],
        "omega_sign_changes": results["omega_sign_changes"],
        "omega_sign_change_note": "omega_theory_at_t_star is exactly 0 (analytical zero). omega_at_t_star is the recorded "
                                  "value on the grid, a floating-point residue of the order of 1e-17 that carries no "
                                  "sign information. The observed sign change is read only from the recorded values at "
                                  "t* - 0.05 s and t* + 0.05 s; no threshold is applied.",
        "files": files,
        "note": "synthetic simulation output; not a measurement of a physical robot"}


def save_analysis(results: dict, c: dict, input_dir, out: Path, command: str = "python -m experiments.analyze_kt6"
                  ) -> Path:
    """Write tables, figures and metadata into the NEW directory ``out``; re-verify the source digests afterwards."""
    code = code_version()  # before mkdir, so the new directory does not make the tree dirty
    out.mkdir(parents=True, exist_ok=False)
    (out / "figures").mkdir()
    _write_csv(out / "ofat_summary.csv", SUMMARY_COLUMNS, results["ofat_summary"])
    _write_csv(out / "combined_summary.csv", SUMMARY_COLUMNS, results["combined_summary"])
    _write_csv(out / "equivalence_checks.csv", EQUIVALENCE_COLUMNS, results["equivalence_checks"])
    _write_csv(out / "numerical_diagnostics.csv", DIAGNOSTIC_COLUMNS, results["numerical_diagnostics"])
    for name, fig in results["figures"].items():
        fig.savefig(out / "figures" / name, dpi=FIG_DPI)
        plt.close(fig)
    after = {n: _sha256(Path(input_dir) / n) for n in SOURCE_FILES}
    if after != c["sha256"]:
        raise RuntimeError(f"source campaign files changed during processing: "
                           f"{[n for n in SOURCE_FILES if after[n] != c['sha256'][n]]}")
    files = ["metadata.json", "ofat_summary.csv", "combined_summary.csv", "equivalence_checks.csv",
             "numerical_diagnostics.csv", *(f"figures/{n}" for n in FIGURE_NAMES)]
    meta = build_metadata(c, results, code, files, command, True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False),
                                       encoding="utf-8")
    return out


def print_summary(results: dict, c: dict, out: Path) -> None:
    rows = {r["run_id"]: r for r in results["rows"]}
    print("KT6 analysis of the KT5 campaign\n" + "=" * 32)
    print(f"Source: {c['dir_name']} | runs: {len(c['configs'])} | instants per run: {N_POINTS} | "
          f"trajectory rows: {len(c['trajectories'])}")
    print(f"Tables: ofat {len(results['ofat_summary'])}, combined {len(results['combined_summary'])}, "
          f"equivalences {len(results['equivalence_checks'])}, diagnostics {len(results['numerical_diagnostics'])}")
    print("\nGlobal maxima over the 22 runs (ties kept):")
    for k, info in results["global_maxima"].items():
        print(f"  {k:<12}{info['value']:.6e}  {', '.join(info['run_ids'])}")
    cc = results["cross_check"]
    print(f"\nCross-check vs historical metrics: {len(cc['divergences'])} divergence(s) "
          f"(rtol {cc['tolerances']['rtol']:g}, atol {cc['tolerances']['atol']:g})")
    for d in cc["divergences"]:
        print(f"  DIVERGENCE {d['run_id']} {d['metric']}: recomputed {d['recomputed']!r} vs {d['historical']!r}")
    print("\nEquivalence pairs:")
    for e in results["equivalence_checks"]:
        print("  " + ", ".join(f"{k}={e[k]:.3e}" if isinstance(e[k], float) else f"{k}={e[k]}"
                               for k in EQUIVALENCE_COLUMNS))
    ref = rows["REF"]
    print("\nREF: " + ", ".join(f"{k}={ref[k]:.9g}" for k in ("a", "alpha", "v_final", "omega_final", "theta_final",
                                                              "path_length", "expected_path_length", "error_L")))
    for o in results["omega_sign_changes"]:
        print(f"omega around t*={o['t_star_theory']:g} s, {o['run_id']}: omega({o['t_before']:g})="
              f"{o['omega_before']:.6g}, omega({o['t_at']:g})={o['omega_at_t_star']:.3e}, omega({o['t_after']:g})="
              f"{o['omega_after']:.6g}; sign change observed across t*: {o['observed_sign_change_across_t_star']}")
    print(f"\nSource files unchanged (SHA-256 verified). Results: {out}")


def main(input_dir=DEFAULT_INPUT, out_root=DEFAULT_OUT_ROOT) -> Path:
    out = build_output_path(out_root, input_dir)
    c = load_campaign(input_dir)
    results = analyze_campaign(c)
    parts = ["python -m experiments.analyze_kt6"]
    if Path(input_dir).resolve() != DEFAULT_INPUT.resolve():
        parts.append(f"--input-dir {_portable(input_dir) if _portable(input_dir) != '<path>' else '<input-dir>'}")
    if Path(out_root).resolve() != DEFAULT_OUT_ROOT.resolve():
        parts.append(f"--out-root {_portable(out_root) if _portable(out_root) != '<path>' else '<out-root>'}")
    save_analysis(results, c, input_dir, out, " ".join(parts))
    print_summary(results, c, out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input-dir", default=DEFAULT_INPUT)
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    args = ap.parse_args()
    main(args.input_dir, args.out_root)
