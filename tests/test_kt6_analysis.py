"""KT6 analysis of the frozen KT5 campaign: loading, validation, derived metrics, tables, figures, outputs."""

import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from experiments import analyze_kt6 as k6

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "results" / "kt5_20261124T044515Z"
SOURCE_FILES = ("experiment_runs.csv", "trajectories.csv", "metrics.csv", "metadata.json")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def campaign():
    return k6.load_campaign(REAL)


@pytest.fixture()
def fresh(campaign):
    return copy.deepcopy(campaign)


@pytest.fixture(scope="module")
def series(campaign):
    return k6.group_trajectories(campaign)


@pytest.fixture(scope="module")
def rows(campaign):
    return k6.build_analysis_rows(campaign)


@pytest.fixture(scope="module")
def saved(campaign, tmp_path_factory):
    out_root = tmp_path_factory.mktemp("kt6_out")
    out = k6.main(input_dir=REAL, out_root=out_root)
    return out


# 1. loading ---------------------------------------------------------------------------------------------------

def test_load_campaign_reads_four_files(campaign):
    assert len(campaign["configs"]) == 22
    assert len(campaign["trajectories"]) == 4422
    assert len(campaign["metrics"]) == 22
    assert campaign["metadata"]["run_count"] == 22
    assert set(campaign["sha256"]) == set(SOURCE_FILES)
    for name in SOURCE_FILES:
        assert campaign["sha256"][name] == _sha(REAL / name)


def test_load_missing_file_names_it(tmp_path):
    src = tmp_path / "src"
    shutil.copytree(REAL, src)
    (src / "metrics.csv").unlink()
    with pytest.raises(FileNotFoundError, match="metrics.csv"):
        k6.load_campaign(src)


def test_load_rejects_unexpected_columns(tmp_path):
    src = tmp_path / "src"
    shutil.copytree(REAL, src)
    text = (src / "metrics.csv").read_text(encoding="utf-8").replace("max_drift", "drift", 1)
    (src / "metrics.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        k6.load_campaign(src)


# 2. dimensions ------------------------------------------------------------------------------------------------

def test_validate_accepts_reference_campaign(campaign):
    k6.validate_campaign(campaign)


def test_validate_rejects_wrong_counts(fresh):
    fresh["trajectories"].pop(5)
    with pytest.raises(ValueError, match="201"):
        k6.validate_campaign(fresh)
    fresh = copy.deepcopy(fresh)
    fresh["configs"].pop()
    with pytest.raises(ValueError):
        k6.validate_campaign(fresh)


# 3. duplicate ids ---------------------------------------------------------------------------------------------

def test_validate_rejects_duplicate_run_ids(fresh):
    fresh["configs"][1]["run_id"] = fresh["configs"][0]["run_id"]
    with pytest.raises(ValueError, match="duplicate"):
        k6.validate_campaign(fresh)


def test_validate_rejects_duplicate_run_time_keys(fresh):
    fresh["trajectories"][1]["t"] = fresh["trajectories"][0]["t"]
    with pytest.raises(ValueError, match="duplicate"):
        k6.validate_campaign(fresh)


# 4. joins -----------------------------------------------------------------------------------------------------

def test_validate_rejects_inconsistent_ids_between_files(fresh):
    fresh["metrics"][3]["run_id"] = "UNKNOWN"
    with pytest.raises(ValueError, match="run_id"):
        k6.validate_campaign(fresh)


def test_validate_rejects_unknown_trajectory_run(fresh):
    for row in fresh["trajectories"][:201]:
        row["run_id"] = "GHOST"
    with pytest.raises(ValueError, match="run_id"):
        k6.validate_campaign(fresh)


# 5. time grids ------------------------------------------------------------------------------------------------

def test_validate_rejects_shifted_time_grid(fresh):
    for row in fresh["trajectories"][201:402]:
        row["t"] += 0.01
    with pytest.raises(ValueError, match="grid"):
        k6.validate_campaign(fresh)


def test_validate_rejects_non_increasing_time(fresh):
    fresh["trajectories"][10]["t"], fresh["trajectories"][11]["t"] = (fresh["trajectories"][11]["t"],
                                                                        fresh["trajectories"][10]["t"])
    with pytest.raises(ValueError, match="increasing"):
        k6.validate_campaign(fresh)


# 6. non-finite and missing values -----------------------------------------------------------------------------

@pytest.mark.parametrize("table,key,value", [("trajectories", "x", float("nan")), ("configs", "m", float("inf")),
                                             ("metrics", "max_abs_r", float("nan")),
                                             ("metrics", "path_length", None)])
def test_validate_rejects_non_finite_or_missing(fresh, table, key, value):
    fresh[table][4][key] = value
    with pytest.raises(ValueError, match="finite|missing"):
        k6.validate_campaign(fresh)


def test_validate_missing_factor_value_only_where_schema_allows(fresh):
    ofat = next(c for c in fresh["configs"] if c["group"] == "ofat")
    ofat["factor_value"] = None
    with pytest.raises(ValueError, match="factor_value"):
        k6.validate_campaign(fresh)


def test_validate_rejects_configuration_off_the_kt5_matrix(fresh):
    fresh["configs"][8]["m"] = 6.0
    with pytest.raises(ValueError, match="matrix|M_5"):
        k6.validate_campaign(fresh)


def test_validate_rejects_metadata_disagreement(fresh):
    fresh["metadata"]["run_count"] = 21
    with pytest.raises(ValueError, match="metadata"):
        k6.validate_campaign(fresh)


# 7-8. derived quantities --------------------------------------------------------------------------------------

def test_derived_ratios_and_theoretical_values():
    cfg = {"m": 5.0, "J": 1.0, "v0": 1.0, "omega0": 0.3, "F": 2.0, "tau": 0.2, "theta0": 0.0}
    d = k6.derive(cfg, T=10.0)
    assert d["a"] == pytest.approx(0.4)
    assert d["alpha"] == pytest.approx(0.2)
    assert d["expected_v_final"] == pytest.approx(5.0)
    assert d["expected_omega_final"] == pytest.approx(2.3)
    assert d["expected_theta_final"] == pytest.approx(0.3 * 10 + 0.2 * 100 / 2)
    assert d["expected_path_length"] == pytest.approx(1.0 * 10 + 0.4 * 100 / 2)


def test_derive_rejects_non_positive_theoretical_speed():
    cfg = {"m": 10.0, "J": 2.0, "v0": 0.5, "omega0": 0.0, "F": -1.0, "tau": 0.0, "theta0": 0.0}
    with pytest.raises(ValueError, match="speed"):
        k6.derive(cfg, T=10.0)


def test_error_L_is_absolute_difference_with_recorded_path_length(rows):
    ref = next(r for r in rows if r["run_id"] == "REF")
    assert ref["a"] == pytest.approx(0.2)
    assert ref["alpha"] == pytest.approx(0.1)
    assert ref["expected_path_length"] == pytest.approx(20.0)
    assert ref["error_L"] == pytest.approx(abs(ref["path_length"] - 20.0), abs=1e-15)
    assert 0 < ref["error_L"] < 1e-6


# 9. groups ----------------------------------------------------------------------------------------------------

def test_ofat_and_combined_tables(rows):
    ofat, comb = k6.build_ofat_summary(rows), k6.build_combined_summary(rows)
    assert len(ofat) == 18 and ofat[0]["run_id"] == "REF"
    assert [r["group"] for r in ofat].count("ofat") == 17
    assert [r["run_id"] for r in comb] == ["C_F0_T0", "C_F4_T0", "C_F0_T0p4", "C_F4_T0p4"]
    for r in ofat + comb:
        assert list(r) == k6.SUMMARY_COLUMNS
    assert ofat[0]["factor_value"] is None


# 10. equivalences ---------------------------------------------------------------------------------------------

def test_equivalence_pairs_on_reference_campaign(campaign, series):
    eq = k6.compute_equivalence_checks(series, campaign["configs"])
    assert [(r["run_a"], r["run_b"]) for r in eq] == [("M_5", "F_4"), ("M_20", "F_1"), ("J_1", "TAU_0p4")]
    assert [r["a"] for r in eq[:2]] == pytest.approx([0.4, 0.1])
    assert eq[2]["alpha"] == pytest.approx(0.2)
    assert list(eq[0]) == k6.EQUIVALENCE_COLUMNS
    for r in eq:
        assert all(np.isfinite(r[k]) and r[k] >= 0 for k in k6.EQUIVALENCE_COLUMNS[3:])


def test_equivalence_differences_are_per_quantity(campaign, series):
    s = copy.deepcopy(series)
    s["F_4"]["x"] = s["F_4"]["x"] + 3e-3
    s["F_4"]["y"] = s["F_4"]["y"] + 4e-3
    s["F_4"]["theta"] = s["F_4"]["theta"] + 0.1
    eq = k6.compute_equivalence_checks(s, campaign["configs"])[0]
    assert eq["max_position_diff"] == pytest.approx(5e-3, abs=1e-6)
    assert eq["max_theta_diff"] == pytest.approx(0.1, abs=1e-6)
    assert eq["max_v_diff"] < 1e-6 and eq["max_omega_diff"] < 1e-6


def test_equivalence_requires_matching_ratios(campaign, series):
    cfgs = copy.deepcopy(campaign["configs"])
    next(c for c in cfgs if c["run_id"] == "F_4")["F"] = 3.0
    with pytest.raises(ValueError, match="ratio"):
        k6.compute_equivalence_checks(series, cfgs)


# 11. cross-checks ---------------------------------------------------------------------------------------------

def test_cross_check_reproduces_historical_metrics(campaign, series):
    cc = k6.cross_check_metrics(campaign, series)
    assert cc["divergences"] == []
    assert cc["n_runs"] == 22
    assert set(cc["max_abs_deviation"]) >= {"x_final", "path_length", "max_abs_r", "error_theta"}
    assert all(v < 1e-9 for v in cc["max_abs_deviation"].values())


def test_cross_check_recomputes_v_and_r_from_raw_components(campaign, series):
    cc = k6.cross_check_metrics(campaign, series)
    assert {"v_series", "r_series"} <= set(cc["max_abs_deviation"])
    for col, key in (("v", "v_series"), ("r", "r_series")):
        s = copy.deepcopy(series)
        s["M_5"][col] = s["M_5"][col].copy()
        s["M_5"][col][100] += 1e-3
        bad = k6.cross_check_metrics(campaign, s)
        assert [(d["run_id"], d["metric"]) for d in bad["divergences"]] == [("M_5", key)]


def test_cross_check_uses_raw_components_not_recorded_v(campaign, series):
    s = copy.deepcopy(series)
    s["REF"]["vx"] = s["REF"]["vx"].copy()
    s["REF"]["vx"][-1] += 1e-3  # raw component altered; recorded v, r columns left as they were
    bad = k6.cross_check_metrics(campaign, s)
    assert {"v_series", "v_final", "r_series"} <= {d["metric"] for d in bad["divergences"] if d["run_id"] == "REF"}


def test_cross_check_reports_divergence_without_overwriting(campaign, series):
    bad = copy.deepcopy(campaign)
    bad["metrics"][0]["path_length"] += 1e-3
    cc = k6.cross_check_metrics(bad, series)
    assert [(d["run_id"], d["metric"]) for d in cc["divergences"]] == [("REF", "path_length")]
    assert bad["metrics"][0]["path_length"] == campaign["metrics"][0]["path_length"] + 1e-3


# 12. numerical maxima -----------------------------------------------------------------------------------------

def test_global_maxima_keep_all_ties():
    diag = [{"run_id": "A", "max_abs_r": 1.0, "error_v": 2.0},
            {"run_id": "B", "max_abs_r": 3.0, "error_v": 5.0},
            {"run_id": "C", "max_abs_r": 3.0, "error_v": 1.0}]
    m = k6.find_global_maxima(diag, ["max_abs_r", "error_v"])
    assert m["max_abs_r"] == {"value": 3.0, "run_ids": ["B", "C"]}
    assert m["error_v"] == {"value": 5.0, "run_ids": ["B"]}


def test_numerical_diagnostics_table_and_maxima(rows):
    diag = k6.build_numerical_diagnostics(rows)
    assert len(diag) == 22 and list(diag[0]) == k6.DIAGNOSTIC_COLUMNS
    assert k6.DIAGNOSTIC_COLUMNS == ["run_id", "max_abs_r", "max_drift", "error_v", "error_omega", "error_theta",
                                    "L_num", "L_th", "error_L"]
    assert k6.MAXIMA_COLUMNS == ["max_abs_r", "max_drift", "error_v", "error_omega", "error_theta", "error_L"]
    by_id = {r["run_id"]: r for r in rows}
    for d in diag:
        assert d["L_num"] == by_id[d["run_id"]]["path_length"]
        assert d["L_th"] == by_id[d["run_id"]]["expected_path_length"]
        assert d["error_L"] == abs(d["L_num"] - d["L_th"])
    m = k6.find_global_maxima(diag, k6.MAXIMA_COLUMNS)
    assert set(m) == set(k6.MAXIMA_COLUMNS)
    for key, info in m.items():
        assert info["value"] == max(r[key] for r in diag)
        assert info["run_ids"] and all(r[key] == info["value"] for r in diag if r["run_id"] in info["run_ids"])


def test_omega_sign_change_observations(campaign, series):
    obs = {o["run_id"]: o for o in k6.omega_sign_change_observations(series, campaign["configs"])}
    # TAU_m0p2 (omega0 = +0.3, alpha = -0.1) also crosses zero theoretically at 3 s, positive -> negative
    assert set(obs) == {"W0_m0p6", "W0_m0p3", "TAU_m0p2"}
    assert obs["TAU_m0p2"]["t_star_theory"] == pytest.approx(3.0)
    assert obs["W0_m0p6"]["t_star_theory"] == pytest.approx(6.0)
    assert obs["W0_m0p3"]["t_star_theory"] == pytest.approx(3.0)
    for o in obs.values():
        assert "t_last_negative" not in o and "t_first_positive" not in o
        assert abs(o["omega_at_t_star"]) < 1e-9
        assert o["index_t_star"] is not None
        t_star = o["t_star_theory"]
        assert [o["t_before"], o["t_at"], o["t_after"]] == pytest.approx([t_star - 0.05, t_star, t_star + 0.05])
        assert o["omega_theory_at_t_star"] == 0.0
    for rid, before, after in (("W0_m0p6", -1, 1), ("W0_m0p3", -1, 1), ("TAU_m0p2", 1, -1)):
        o = obs[rid]
        assert np.sign(o["omega_before"]) == before and np.sign(o["omega_after"]) == after
        assert abs(o["omega_before"]) == pytest.approx(0.005, abs=1e-9)  # |alpha| * 0.05 s
        assert abs(o["omega_after"]) == pytest.approx(0.005, abs=1e-9)
        assert o["observed_sign_change_across_t_star"] is True


# 13. figures --------------------------------------------------------------------------------------------------

def test_generate_figures_returns_six_named_figures(campaign, series, rows):
    figs = k6.generate_figures(series, campaign["configs"], rows)
    assert list(figs) == k6.FIGURE_NAMES
    for f in figs.values():
        plt.close(f)
    assert plt.get_fignums() == []


def test_constraint_figure_handles_zero_values(campaign, series, rows):
    rows = copy.deepcopy(rows)
    rows[5]["max_abs_r"] = rows[5]["max_drift"] = 0.0
    figs = k6.generate_figures(series, campaign["configs"], rows)
    for f in figs.values():
        plt.close(f)


def test_save_analysis_writes_and_closes_six_figures(saved):
    pngs = sorted(p.name for p in (saved / "figures").glob("*.png"))
    assert pngs == sorted(k6.FIGURE_NAMES)
    for p in (saved / "figures").glob("*.png"):
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert plt.get_fignums() == []


# 14. outputs --------------------------------------------------------------------------------------------------

def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_output_tables_round_trip(saved, rows):
    for name, n, cols in [("ofat_summary.csv", 18, k6.SUMMARY_COLUMNS),
                          ("combined_summary.csv", 4, k6.SUMMARY_COLUMNS),
                          ("equivalence_checks.csv", 3, k6.EQUIVALENCE_COLUMNS),
                          ("numerical_diagnostics.csv", 22, k6.DIAGNOSTIC_COLUMNS)]:
        data = _read(saved / name)
        assert len(data) == n and list(data[0]) == cols
    ofat = {r["run_id"]: r for r in _read(saved / "ofat_summary.csv")}
    ref = next(r for r in rows if r["run_id"] == "REF")
    assert float(ofat["REF"]["path_length"]) == ref["path_length"]
    assert ofat["REF"]["factor_value"] == ""
    diag = {r["run_id"]: r for r in _read(saved / "numerical_diagnostics.csv")}
    assert float(diag["REF"]["error_L"]) == ref["error_L"]


def test_metadata_content_and_privacy(saved, campaign):
    text = (saved / "metadata.json").read_text(encoding="utf-8")
    meta = json.loads(text)
    assert meta["source_campaign"]["id"] == REAL.name
    assert meta["source_campaign"]["generating_commit"] == campaign["metadata"]["code"]["commit"]
    assert meta["source_campaign"]["sha256"] == campaign["sha256"]
    assert {"commit", "dirty"} <= set(meta["analysis_code"])
    assert {"python", "numpy", "scipy", "matplotlib"} <= set(meta["software"])
    assert meta["run_count"] == 22 and meta["n_points_per_run"] == 201
    assert meta["reproduction_command"].startswith("python -m experiments.analyze_kt6")
    assert "error_L" in meta["new_metrics"]
    assert "metadata.json" in meta["files"] and "figures/F6_constraint_diagnostics.png" in meta["files"]
    assert meta["source_integrity_after_processing"] is True
    assert str(ROOT) not in text and str(saved.parent) not in text and "private" not in text.lower()


# 15. source files untouched, CLI safety -----------------------------------------------------------------------

def test_source_files_unchanged(saved, campaign):
    for name in SOURCE_FILES:
        assert _sha(REAL / name) == campaign["sha256"][name]


def test_output_dir_is_new_and_outside_source(tmp_path):
    out = k6.build_output_path(tmp_path, REAL)
    assert out.parent == tmp_path and out.name.startswith("kt6_") and not out.exists()
    with pytest.raises(ValueError, match="inside"):
        k6.build_output_path(REAL, REAL)
    with pytest.raises(ValueError, match="inside"):
        k6.build_output_path(REAL / "sub", REAL)


def test_existing_output_directory_is_never_overwritten(tmp_path, monkeypatch):
    out = k6.build_output_path(tmp_path, REAL)
    out.mkdir()
    monkeypatch.setattr(k6, "_utc_stamp", lambda: out.name[len("kt6_"):])
    with pytest.raises(FileExistsError):
        k6.build_output_path(tmp_path, REAL)


# integration --------------------------------------------------------------------------------------------------

def test_integration_on_reference_campaign(saved, campaign, series):
    results = k6.analyze_campaign(campaign)
    maxima = results["global_maxima"]
    assert set(maxima) == set(k6.MAXIMA_COLUMNS)
    assert results["cross_check"]["divergences"] == []
    assert len(results["equivalence_checks"]) == 3
    assert (saved / "metadata.json").exists()
    plt.close("all")
