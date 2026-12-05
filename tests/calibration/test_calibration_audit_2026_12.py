"""Acceptance tests for the 2026-12 m/q calibration audit (docs/calibration_audit_2026-12/REPORT.md, section 6).

Synthetic tests always run. The real-data tests (Nimonic 90 run 2309, A718 run 2138) take minutes and run only when
``PYCCAPT_CALIBRATION_REAL_DATA`` names the folder that holds the two files.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyccapt.calibration.core import adaptive_residual_calibration as residual
from pyccapt.calibration.core.calibration_advanced import (
    JOINT_EXTENDED_FEATURE_NAMES, JOINT_FEATURE_NAMES, _fit_centered_radial_bowl, _joint_feature_matrix,
    _predict_joint_factors,
)
from pyccapt.calibration.core.calibration_evaluator import (
    Reference, calibration_score, evaluate_calibration, interleaved_halves, isotope_ratio_by_ring, peak_profile,
    uniformity_map,
)
from pyccapt.calibration.core.correction_models import (
    _predict_bowl_model, bowl_corr_cubic, bowl_corr_radial_centered, cubic_bowl_design,
)
from pyccapt.calibration.core.diagnostics import initial_calibration
from pyccapt.calibration.core.exceptions import CalibrationInputError
from pyccapt.calibration.core.share_variables import Variables
from pyccapt.calibration.core.sqrt_mass_calibration import (
    SqrtMassConfig, apply_sqrt_mass_model, calibrate_sqrt_mass, sqrt_mass_calibration,
)

MASSES = {"m14": 14.5, "m27": 27.0, "m29": 29.0, "m30": 30.0, "m58": 58.0}
WEIGHTS = np.array([0.10, 0.15, 0.40, 0.20, 0.15])


def synthetic_run(n=800_000, seed=1, t0_error_ns=5.0, bowl_voltage=True, drift_offset=True, width=6e-4):
    """Ions at known m/q with a t0 error, an off-centre cubic bowl that changes with voltage and drift in A and B.

    A global affine fit onto the true values plays the coarse prior calibration, as the method expects.
    """
    rng = np.random.default_rng(seed)
    masses = np.array(list(MASSES.values()))
    true_m = masses[rng.choice(len(masses), n, p=WEIGHTS)]
    i = np.arange(n) / n
    v = 4000.0 + 4000.0 * i + rng.normal(0, 20, n)
    r = 4.0 * np.sqrt(rng.random(n))
    phi = 2 * np.pi * rng.random(n)
    x, y = r * np.cos(phi), r * np.sin(phi)
    q_true = np.sqrt(true_m)
    tail = np.abs(rng.exponential(width * 0.5, n)) * (rng.random(n) < 0.2)
    q_meas = q_true * (1 + rng.normal(0, width, n) + tail)
    k = 93.0 * np.sqrt(5600.0 / v) * np.sqrt(x**2 + y**2 + 11.0**2) / 11.0
    u, w = (x - 0.7) / 4.0, (y - 0.9) / 4.0
    surface = 3e-4 * (u**2 + w**2) + 2e-4 * u**3 - 1.5e-4 * u * w**2 + 1e-4 * w
    a = (1 + surface * ((1 + 0.6 * (v - 6000) / 2000) if bowl_voltage else 1)) * (1 + 3e-4 * np.sin(3 * np.pi * i))
    q_obs = a * (q_meas + t0_error_ns / k) + (0.002 * (i - 0.5) if drift_offset else 0.0)
    coef = np.polyfit(q_obs[::50], q_true[::50], 1)
    return (coef[0] * q_obs + coef[1]) ** 2, x, y, v


def _apex_errors_ppm(values):
    return {name: (peak_profile(values, m, m * 0.005)["apex"] / m - 1) * 1e6 for name, m in MASSES.items()}


# --------------------------------------------------------------------------- 6.1 / 6.2 synthetic acceptance

@pytest.fixture(scope="module")
def full_error_run():
    return synthetic_run()


def test_detailed_mode_recovers_mass_dependent_errors(full_error_run):
    mc, x, y, v = full_error_run
    result = calibrate_sqrt_mass(mc, x, y, v, MASSES, mode="detailed")
    errors = _apex_errors_ppm(result.calibrated)
    assert all(abs(e) < 50 for e in errors.values()), errors
    config = result.model["config"]
    assert config["drift"] == "offset"
    assert config["detector"] != "off"
    before = evaluate_calibration(mc, x, y, MASSES)
    after = evaluate_calibration(result.calibrated, x, y, MASSES)
    assert calibration_score(after) < calibration_score(before)
    assert after["references"]["m29"]["mrp10"] > 1.5 * before["references"]["m29"]["mrp10"]


def test_fast_mode_recovers_apexes_within_300_ppm(full_error_run):
    mc, x, y, v = full_error_run
    result = calibrate_sqrt_mass(mc, x, y, v, MASSES, mode="fast")
    errors = _apex_errors_ppm(result.calibrated)
    assert all(abs(e) < 300 for e in errors.values()), errors
    assert result.model["config"]["detector"] == "cubic"


def test_multiplicative_only_error_keeps_no_offset_or_voltage_terms():
    mc, x, y, v = synthetic_run(t0_error_ns=0.0, bowl_voltage=False, drift_offset=False, seed=3)
    result = calibrate_sqrt_mass(mc, x, y, v, MASSES, mode="detailed")
    config = result.model["config"]
    assert config["drift"] != "offset"
    assert not config["detector_offset"]
    assert not config["voltage_coupling"]
    before = evaluate_calibration(mc, x, y, MASSES)
    after = evaluate_calibration(result.calibrated, x, y, MASSES)
    assert calibration_score(after) <= calibration_score(before)
    assert all(abs(e) < 50 for e in _apex_errors_ppm(result.calibrated).values())


def test_model_replays_and_leaves_invalid_rows_unchanged(full_error_run):
    mc, x, y, v = (a[:200_000].copy() for a in full_error_run)
    mc[[5, 17]] = [np.nan, -1.0]
    x[9] = np.nan
    config = SqrtMassConfig(drift="offset", n_chunks=8, detector="quadratic", detector_offset=True)
    result = calibrate_sqrt_mass(mc, x, y, v, MASSES, mode="custom", config=config)
    assert np.isnan(result.calibrated[5]) and result.calibrated[17] == -1.0
    assert np.isfinite(result.calibrated[9])
    np.testing.assert_allclose(apply_sqrt_mass_model(result.model, mc, x, y, v), result.calibrated, equal_nan=True)
    with pytest.raises(CalibrationInputError):
        apply_sqrt_mass_model(result.model, mc[:-1], x[:-1], y[:-1], v[:-1])


def test_absolute_stage_ignores_relative_only_references(full_error_run):
    mc, x, y, v = (a[:300_000] for a in full_error_run)
    shifted = mc.copy()
    near14 = np.abs(shifted - 14.5) < 0.2
    shifted[near14] *= 1.006          # an energy-deficit-like offset on one reference only
    result = calibrate_sqrt_mass(shifted, x, y, v, MASSES, mode="custom", relative_only=("m14",),
                                 config=SqrtMassConfig())
    errors = _apex_errors_ppm(result.calibrated)
    assert all(abs(errors[k]) < 300 for k in ("m27", "m29", "m30", "m58")), errors


def test_laser_run_without_pulse_column_runs_through_variables(full_error_run):
    mc, x, y, v = (a[:200_000] for a in full_error_run)
    frame = pd.DataFrame({"mc (Da)": mc, "mc_uc (Da)": mc, "t (ns)": np.sqrt(mc) * 90.0, "high_voltage (V)": v,
                          "pulse_l (pJ)": np.full(mc.size, 30.0), "x_det (cm)": x, "y_det (cm)": y})
    variables = Variables()
    variables.sync_from_data(frame, update_backups=True)
    variables.mc_calib = mc.copy()
    result = sqrt_mass_calibration(variables, MASSES, mode="fast")
    assert np.array_equal(variables.mc_calib, result.calibrated)
    assert result.model["stages"]


# --------------------------------------------------------------------------- 6.3 adaptive residual regression

def test_adaptive_residual_removes_relative_drift_equally_at_all_masses():
    rng = np.random.default_rng(7)
    masses = np.array([14.5, 29.0, 58.0])
    n = 240_000
    true_m = masses[rng.integers(0, 3, n)]
    ramp = 1000e-6 * np.arange(n) / n                       # +1000 ppm over the run, the same at every mass
    values = true_m * (1 + ramp) * (1 + rng.normal(0, 4e-4, n))
    template = residual._build_peak_template(values, {"x1": 28.95, "x2": 29.08, "position": 29.0145}, 0.002)
    correction, info = residual._fit_temporal_residual(values, template, n_windows=24, overlap=0.5,
                                                       min_window_ions=40, smoothing=0.5)
    assert info["n_observations"] >= 4
    corrected = residual._apply_relative_shift(values, correction)
    quarter = n // 4
    for m in masses:
        first = peak_profile(corrected[:quarter], m, m * 0.004)["apex"]
        last = peak_profile(corrected[-quarter:], m, m * 0.004)["apex"]
        before = (peak_profile(values[-quarter:], m, m * 0.004)["apex"]
                  - peak_profile(values[:quarter], m, m * 0.004)["apex"]) / m * 1e6
        assert before > 600
        assert abs((last - first) / m * 1e6) < 20, (m, (last - first) / m * 1e6)


# --------------------------------------------------------------------------- unit tests of the changed stages

def test_initial_calibration_scales_flight_time_not_raw_time():
    x = np.array([0.0, 3.0, -2.0, 1.0])
    y = np.array([0.0, 1.0, 2.5, -3.0])
    v = np.array([5000.0, 6000.0, 7000.0, 8000.0])
    t = np.array([400.0, 420.0, 380.0, 360.0])
    frame = pd.DataFrame({"t (ns)": t, "high_voltage (V)": v, "x_det (cm)": x, "y_det (cm)": y})
    d = (x * 10) ** 2 + (y * 10) ** 2 + 110.0**2
    factor = np.sqrt(d.mean() / d) * np.sqrt(v / v.mean())
    np.testing.assert_allclose(initial_calibration(frame, 110.0), t * factor)
    np.testing.assert_allclose(initial_calibration(frame, 110.0, t0_ns=19.0), (t - 19.0) * factor + 19.0)
    with pytest.raises(CalibrationInputError):
        initial_calibration(frame, 110.0, t0_ns=np.nan)


def test_centred_radial_bowl_recovers_free_centre():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(-35, 35, 4000), rng.uniform(-35, 35, 4000)
    truth = (1.0, 2e-5, 3e-9, 6.6, 8.7)
    t = bowl_corr_radial_centered([x, y], *truth) + rng.normal(0, 1e-5, x.size)
    fitted = _fit_centered_radial_bowl(x, y, t, robust=True)
    assert fitted["model"] == "radial_centered"
    np.testing.assert_allclose(fitted["parameters"][3:], truth[3:], atol=0.3)
    np.testing.assert_allclose(_predict_bowl_model("robust_fit", fitted, x, y), t, atol=5e-5)


def test_cubic_bowl_model_round_trip():
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-3, 3, 500), rng.uniform(-3, 3, 500)
    coef = rng.normal(0, 1e-3, 10)
    coef[0] = 1.0
    t = bowl_corr_cubic([x, y], *coef)
    fitted = np.linalg.lstsq(cubic_bowl_design(x, y), t, rcond=None)[0]
    np.testing.assert_allclose(fitted, coef, atol=1e-10)
    model = {"model": "cubic_linear", "parameters": fitted.tolist()}
    np.testing.assert_allclose(_predict_bowl_model("curve_fit", model, x, y), t)
    with pytest.raises(ValueError):
        bowl_corr_cubic([x, y], *coef[:9])


def test_joint_model_extended_terms_and_parameter_count():
    rng = np.random.default_rng(5)
    v, x, y = rng.uniform(4000, 8000, 50), rng.uniform(-30, 30, 50), rng.uniform(-30, 30, 50)
    standard = _joint_feature_matrix(v, x, y, 6000, 1000, 30)
    extended = _joint_feature_matrix(v, x, y, 6000, 1000, 30, extended_terms=True)
    assert standard.shape[1] == len(JOINT_FEATURE_NAMES)
    assert extended.shape[1] == len(JOINT_FEATURE_NAMES) + len(JOINT_EXTENDED_FEATURE_NAMES)
    np.testing.assert_array_equal(extended[:, :standard.shape[1]], standard)
    params = np.zeros(extended.shape[1])
    params[0], params[-1] = 1.0, 1e-3
    np.testing.assert_allclose(_predict_joint_factors(v, x, y, params, 6000, 1000, 30, chunk_size=7),
                               np.clip(extended @ params, np.finfo(float).eps, None))
    with pytest.raises(CalibrationInputError):
        _predict_joint_factors(v, x, y, np.ones(13), 6000, 1000, 30)


def test_evaluator_mrp_drift_uniformity_and_isotope_ratio():
    rng = np.random.default_rng(6)
    n = 400_000
    x, y = rng.uniform(-3, 3, n), rng.uniform(-3, 3, n)
    sigma = 29.0 / 300 / 2.3548
    is_minor = rng.random(n) < 0.3
    values = np.where(is_minor, 30.0, 29.0) + rng.normal(0, sigma, n)
    report = evaluate_calibration(values, x, y, {"a": 29.0}, uniformity_windows=[("all", 28.5, 30.5)],
                                  uniformity_grid=6, uniformity_min_events=2000,
                                  ratio_pairs=[("b/a", 29.0, 30.0, 0.3 / 0.7)])
    entry = report["references"]["a"]
    assert abs(entry["error_ppm"]) < 100
    assert entry["mrp50"] == pytest.approx(300, rel=0.05)
    assert entry["mrp10"] == pytest.approx(300 * 2.3548 / 4.2919, rel=0.06)
    assert entry["drift_ppm"] < 200
    assert report["uniformity_ppm"]["all"] < 60
    assert all(abs(r) < 3 for r in report["isotope_ratio_pct"]["b/a"])
    shifted = values * np.where(x > 0, 1 + 1e-3, 1.0)
    assert uniformity_map(shifted, x, y, 28.5, 30.5, grid=6, min_events=2000)[0] > 300
    ratio = isotope_ratio_by_ring(values, x, y, 29.0, 30.0, 0.3 / 0.7, n_rings=2)
    assert len(ratio) == 2
    halves = interleaved_halves(10, block_size=3)
    assert halves.tolist() == [True] * 3 + [False] * 3 + [True] * 3 + [False]
    with pytest.raises(CalibrationInputError):
        Reference("bad", -1.0)


# --------------------------------------------------------------------------- 6.4 / 6.5 real data (opt-in)

REAL_DATA = os.environ.get("PYCCAPT_CALIBRATION_REAL_DATA")
NI_REFERENCES = {"27Al2+": 13.4908, "48Ti2+": 23.9739, "52Cr2+": 25.9703, "53Cr2+": 26.4702, "56Fe2+": 27.9675,
                 "58Ni2+": 28.9676, "59Co2+": 29.4666, "60Ni2+": 29.9654, "62Ni2+": 30.9642}


def _real_run(prefix):
    if not REAL_DATA:
        pytest.skip("set PYCCAPT_CALIBRATION_REAL_DATA to the Nimonic90_A718_Oxcart folder to run")
    files = sorted(Path(REAL_DATA).glob(f"{prefix}_*.h5"))
    files = [f for f in files if "range" not in f.name]
    if not files:
        pytest.skip(f"run {prefix} not found in {REAL_DATA}")
    frame = pd.read_hdf(files[0], "df")
    return (frame["mc (Da)"].to_numpy(float), frame["x_det (cm)"].to_numpy(float),
            frame["y_det (cm)"].to_numpy(float), frame["high_voltage (V)"].to_numpy(float))


def _real_report(values, x, y):
    return evaluate_calibration(values, x, y, NI_REFERENCES, guesses={"27Al2+": 13.4908 * 1.006},
                                uniformity_windows=[("Ni/Co", 28, 31)],
                                ratio_pairs=[("60/58", 28.9676, 29.9654, 26.223 / 68.077)])


def _finite_or(value, fallback):
    return value if np.isfinite(value) else fallback


# MRP10 thresholds of REPORT section 6 came from evalcal.py, whose fixed +-0.15 Da window clips the thermal tail by an
# amount that depends on the apex offset. Here MRP10 is compared with the stored calibration under the same evaluator.

@pytest.mark.performance
def test_real_nimonic90_run_2309_detailed():
    mc, x, y, v = _real_run("2309")
    stored = _real_report(mc, x, y)
    result = calibrate_sqrt_mass(mc, x, y, v, NI_REFERENCES, mode="detailed", relative_only=("27Al2+",))
    report = _real_report(result.calibrated, x, y)
    ni = report["references"]["58Ni2+"]
    assert ni["mrp50"] >= 240
    assert _finite_or(ni["mrp10"], 0) >= _finite_or(stored["references"]["58Ni2+"]["mrp10"], 0)
    assert ni["drift_ppm"] <= 700
    assert report["uniformity_ppm"]["Ni/Co"] <= 200
    for name in ("48Ti2+", "52Cr2+", "58Ni2+", "59Co2+"):
        assert abs(report["references"][name]["error_ppm"]) <= 300, name
    inner, inner_stored = report["isotope_ratio_pct"]["60/58"][:3], stored["isotope_ratio_pct"]["60/58"][:3]
    assert all(abs(r) <= 5 for r in inner)
    assert np.mean(np.abs(inner)) < np.mean(np.abs(inner_stored))


@pytest.mark.performance
def test_real_a718_run_2138_detailed():
    mc, x, y, v = _real_run("2138")
    stored = _real_report(mc, x, y)
    result = calibrate_sqrt_mass(mc, x, y, v, NI_REFERENCES, mode="detailed", relative_only=("27Al2+",))
    assert "59Co2+" in result.model["rejected_references"]        # A718: the peak near 29.47 Da is not Co
    report = _real_report(result.calibrated, x, y)
    ni = report["references"]["58Ni2+"]
    assert ni["mrp10"] >= stored["references"]["58Ni2+"]["mrp10"] and ni["mrp50"] >= 430
    assert report["uniformity_ppm"]["Ni/Co"] <= 100
    assert abs(ni["error_ppm"]) <= 300
