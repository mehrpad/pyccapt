"""Multi-reference m/q calibration in sqrt(m/q) space.

Time of flight is linear in sqrt(m/q): ``t - t0 ~ L sqrt(m/q) / sqrt(V)``. A wrong
t0 is therefore an offset in sqrt(m/q), a wrong flight length or voltage a
scale, and the energy deficit mostly an offset. The model is

    q = sqrt(mc);   q_cal = A(.) * q + B(.);   mc_cal = q_cal**2

with A (scale) and B (offset, an effective local t0) fitted to several
identified reference peaks at once, in three stages:

1. drift: A, B per acquisition chunk, smoothed over acquisition order;
2. detector x voltage: A, B per detector cell and voltage band, fitted with a
   polynomial surface in (x, y) (cubic absorbs an off-centre bowl), optionally
   coupled to voltage;
3. global absolute: one affine fit onto the true m/q of the absolute references.

Stages 1 and 2 use relative targets (each reference's own whole-run apex), so
references with an energy deficit (Al) or molecular ions may serve there; the
absolute stage uses only references marked ``absolute``.

``mode='detailed'`` chooses the optional term groups by held-out validation:
each group is kept only if fitting on one half of the acquisition blocks and
scoring on the other improves the score (``calibration_evaluator``) by more than
the noise, the score difference between the two halves under the same model.
``mode='fast'`` fits a cubic detector surface and the absolute stage, without
selection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.interpolate import UnivariateSpline

from pyccapt.calibration.core.calibration_evaluator import (
    as_references, calibration_score, evaluate_calibration, format_report, interleaved_halves, peak_profile,
    refine_apex,
)
from pyccapt.calibration.core.exceptions import CalibrationInputError

MODEL_VERSION = 1
_COUPLING_TERMS = ("v", "v_x", "v_y", "v_x2", "v_xy", "v_y2")


@dataclass(frozen=True)
class SqrtMassConfig:
    """Term groups of the model. ``detailed`` mode chooses them by held-out validation."""
    drift: str = "off"                 # 'off' | 'scale' | 'offset'
    n_chunks: int = 32
    drift_smoothing: float = 0.02      # spline smoothing as a fraction of n_chunks * var
    detector: str = "off"              # 'off' | 'quadratic' | 'cubic'
    detector_offset: bool = False      # also fit a B surface (local t0)
    voltage_coupling: bool = False
    voltage_bands: int = 1
    grid: int = 10
    passes: int = 1
    absolute: bool = True

    def __post_init__(self):
        if self.drift not in ("off", "scale", "offset"):
            raise CalibrationInputError("drift must be 'off', 'scale' or 'offset'")
        if self.detector not in ("off", "quadratic", "cubic"):
            raise CalibrationInputError("detector must be 'off', 'quadratic' or 'cubic'")
        if int(self.n_chunks) < 2 or int(self.grid) < 2 or int(self.voltage_bands) < 1 or int(self.passes) < 1:
            raise CalibrationInputError("n_chunks and grid must be >= 2, voltage_bands and passes >= 1")


@dataclass
class SqrtMassResult:
    calibrated: np.ndarray
    model: dict
    selection: list = field(default_factory=list)
    report_before: dict | None = None
    report_after: dict | None = None

    def summary(self):
        lines = []
        if self.selection:
            lines.append("held-out selection (score: lower is better; noise = |gain on half A - gain on half B|):")
            for row in self.selection:
                mark = "kept" if row["accepted"] else "dropped"
                lines.append(f"  {row['group']:>16s} {row['choice']!s:>10s}: {row['score']:+.4f} "
                             f"(noise {row['noise']:.4f}, current {row['current']:+.4f}) {mark}")
        lines.append("final terms: " + ", ".join(f"{k}={v}" for k, v in self.model["config"].items()))
        for key, label in (("rejected_references", "rejected (far from the common offset)"),
                           ("missing_references", "not found")):
            if self.model.get(key):
                lines.append(f"references {label}: {', '.join(self.model[key])}")
        for title, report in (("before", self.report_before), ("after", self.report_after)):
            if report:
                lines.append(f"-- {title}\n{format_report(report)}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- apex finding

def _apex(values, guess, half, min_counts):
    """Parabolic apex of a lightly smoothed local histogram; NaN when sparse or at the window edge."""
    local = values[np.abs(values - guess) < half]
    n = local.size
    if n < min_counts:
        return np.nan, n
    n_bins = 40
    edges = np.linspace(guess - half, guess + half, n_bins + 1)
    step = edges[1] - edges[0]
    centers = edges[:-1] + step / 2
    hist = np.convolve(np.histogram(local, edges)[0].astype(float), np.ones(3) / 3, "same")
    i = int(np.argmax(hist))
    if i < 2 or i > n_bins - 3:
        return np.nan, n
    top = hist[i]
    lo, hi = i, i
    while lo > 0 and hist[lo] > 0.5 * top:
        lo -= 1
    while hi < n_bins - 1 and hist[hi] > 0.5 * top:
        hi += 1
    fwhm = max((hi - lo) * step, 3 * step)
    return refine_apex(local, centers[i], fwhm), n


def _whole_apexes(q, guesses, halves, min_counts):
    return np.array([_apex(q, g, h, min_counts)[0] for g, h in zip(guesses, halves)])


def _apexes_by_label(q, labels, n_labels, guesses, halves, min_counts):
    """Apex (and counts) of every reference in every label group; labels < 0 are ignored."""
    apexes = np.full((n_labels, len(guesses)), np.nan)
    counts = np.zeros((n_labels, len(guesses)))
    for r, (g, h) in enumerate(zip(guesses, halves)):
        if not np.isfinite(g):
            continue
        sel = np.flatnonzero((np.abs(q - g) < h) & (labels >= 0))
        if sel.size == 0:
            continue
        lab = labels[sel]
        order = np.argsort(lab, kind="stable")
        values = q[sel][order]
        bounds = np.searchsorted(lab[order], np.arange(n_labels + 1))
        for k in range(n_labels):
            if bounds[k + 1] - bounds[k] >= min_counts:
                apexes[k, r], counts[k, r] = _apex(values[bounds[k]:bounds[k + 1]], g, h, min_counts)
    return apexes, counts


def _fit_ab(apexes, counts, targets, offset):
    """Weighted least squares ``targets = A * apexes + B`` (or scale only); returns (A, B, weight)."""
    keep = np.isfinite(apexes) & np.isfinite(targets) & (counts > 0)
    if not np.any(keep):
        return np.nan, np.nan, 0.0
    a, t, w = apexes[keep], targets[keep], np.sqrt(counts[keep])
    if offset and keep.sum() >= 2 and np.ptp(t) > 0:
        coef = np.linalg.lstsq(np.column_stack([a, np.ones(a.size)]) * w[:, None], t * w, rcond=None)[0]
        return float(coef[0]), float(coef[1]), float(counts[keep].sum())
    return float(np.sum(w**2 * a * t) / np.sum(w**2 * a * a)), 0.0, float(counts[keep].sum())


# --------------------------------------------------------------------------- stages

def _surface_features(x, y, v, stage):
    radius = stage["radius"]
    u = np.clip(x / radius, -1.05, 1.05)
    w = np.clip(y / radius, -1.05, 1.05)
    deg = stage["degree"]
    cols = [u**i * w**j for i in range(deg + 1) for j in range(deg + 1 - i)]
    if stage["coupling"]:
        vs = (v - stage["v_center"]) / stage["v_scale"]
        cols += [vs, vs * u, vs * w, vs * u * u, vs * u * w, vs * w * w]
    return np.column_stack(cols)


def _stage_factors(stage, event_index, x, y, v):
    """Per-event (A, B) of one fitted stage."""
    n = len(event_index)
    if stage["kind"] == "global":
        return np.full(n, stage["A"]), np.full(n, stage["B"])
    if stage["kind"] == "drift":
        return (np.interp(event_index, stage["centres"], stage["A"]),
                np.interp(event_index, stage["centres"], stage["B"]))
    a, b = np.ones(n), np.zeros(n)
    usable = np.isfinite(x) & np.isfinite(y)
    if stage["coupling"]:
        usable &= np.isfinite(v)
    if np.any(usable):
        features = _surface_features(x[usable], y[usable], v[usable], stage)
        a[usable] = features @ np.asarray(stage["coef_A"])
        b[usable] = features @ np.asarray(stage["coef_B"])
    return a, b


def _apply_stages(stages, q, event_index, x, y, v):
    q = np.array(q, dtype=float, copy=True)
    for stage in stages:
        a, b = _stage_factors(stage, event_index, x, y, v)
        q = a * q + b
    return q


def _smooth(centres, values, weights, factor):
    if len(centres) < 4 or np.ptp(values) == 0:
        return np.asarray(values, dtype=float)
    w = np.sqrt(weights) / np.mean(np.sqrt(weights))
    spline = UnivariateSpline(centres, values, w=w, s=len(centres) * np.var(values) * factor, k=3)
    return spline(centres)


def _fit_drift(q, event_index, guesses, halves, config, min_counts):
    targets = _whole_apexes(q, guesses, halves, min_counts)
    labels = (np.arange(len(q)) * int(config.n_chunks)) // max(len(q), 1)
    apexes, counts = _apexes_by_label(q, labels, int(config.n_chunks), targets, halves, min_counts)
    rows = []
    for k in range(int(config.n_chunks)):
        a, b, w = _fit_ab(apexes[k], counts[k], targets, config.drift == "offset")
        if np.isfinite(a):
            rows.append((float(np.mean(event_index[labels == k])), a, b, w))
    if not rows:
        return None
    centres, a_values, b_values, weights = map(np.asarray, zip(*rows))
    # A and B are strongly anti-correlated (B ~ -(A - 1) * q). Smoothing them
    # separately would break that cancellation, so smooth A and the value at
    # the pivot q_p (the mean reference position), C = A q_p + B, instead.
    pivot = float(np.nanmean(targets))
    c_values = a_values * pivot + b_values
    a_smooth = _smooth(centres, a_values, weights, config.drift_smoothing)
    c_smooth = _smooth(centres, c_values, weights, config.drift_smoothing)
    return {"kind": "drift", "centres": centres.tolist(), "A": a_smooth.tolist(),
            "B": (c_smooth - a_smooth * pivot).tolist()}


def _fit_detector(q, x, y, v, guesses, halves, config, min_counts):
    targets = _whole_apexes(q, guesses, halves, min_counts)
    usable = np.isfinite(x) & np.isfinite(y) & np.isfinite(v)
    if np.count_nonzero(usable) < min_counts:
        return None
    radius = float(np.max(np.hypot(x[usable], y[usable])))
    bands = int(config.voltage_bands) if config.voltage_coupling else 1
    band_edges = np.quantile(v[usable], np.linspace(0, 1, bands + 1))
    band = np.clip(np.searchsorted(band_edges, v, side="right") - 1, 0, bands - 1)
    grid = int(config.grid)
    edges = np.linspace(-radius, radius, grid + 1)
    ix = np.clip(np.digitize(x, edges) - 1, 0, grid - 1)
    iy = np.clip(np.digitize(y, edges) - 1, 0, grid - 1)
    labels = np.where(usable, band * grid * grid + ix * grid + iy, -1)
    n_labels = bands * grid * grid
    apexes, counts = _apexes_by_label(q, labels, n_labels, targets, halves, min_counts)
    rows = []
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(n_labels + 1))
    for k in range(n_labels):
        a, b, w = _fit_ab(apexes[k], counts[k], targets, config.detector_offset)
        if np.isfinite(a):
            members = order[bounds[k]:bounds[k + 1]]
            rows.append((x[members].mean(), y[members].mean(), np.median(v[members]), a, b, w))
    stage = {"kind": "detector", "radius": radius, "degree": 3 if config.detector == "cubic" else 2,
             "coupling": bool(config.voltage_coupling), "v_center": float(np.median(v[usable])),
             "v_scale": float(max(np.std(v[usable]), 1.0)), "band_edges": band_edges.tolist()}
    if not rows:
        return None
    cx, cy, cv, a_values, b_values, weights = map(np.asarray, zip(*rows))
    features = _surface_features(cx, cy, cv, stage)
    if len(rows) < 2 * features.shape[1]:
        return None
    w = np.sqrt(weights)
    stage["coef_A"] = np.linalg.lstsq(features * w[:, None], a_values * w, rcond=None)[0].tolist()
    stage["coef_B"] = (np.linalg.lstsq(features * w[:, None], b_values * w, rcond=None)[0].tolist()
                       if config.detector_offset else [0.0] * features.shape[1])
    stage["n_cells"] = len(rows)
    return stage


def _fit_global(q, guesses, halves, true_q, absolute_mask, min_counts):
    apexes = _whole_apexes(q, guesses, halves, min_counts)
    keep = absolute_mask & np.isfinite(apexes)
    if not np.any(keep):
        return None
    if keep.sum() >= 2:
        a, b = np.polyfit(apexes[keep], true_q[keep], 1)
    else:
        a, b = float(true_q[keep][0] / apexes[keep][0]), 0.0
    return {"kind": "global", "A": float(a), "B": float(b), "references_used": int(keep.sum())}


def _fit_model(q, event_index, x, y, v, guesses, halves, true_q, absolute_mask, config, min_counts):
    """Fit the configured stages on the given events; returns the list of stage dicts."""
    q = np.array(q, dtype=float, copy=True)
    guesses = np.array(guesses, dtype=float, copy=True)
    stages = []
    for _ in range(int(config.passes)):
        fitted = []
        if config.drift != "off":
            fitted.append(lambda qq, g: _fit_drift(qq, event_index, g, halves, config, min_counts))
        if config.detector != "off":
            fitted.append(lambda qq, g: _fit_detector(qq, x, y, v, g, halves, config, min_counts))
        if config.absolute:
            fitted.append(lambda qq, g: _fit_global(qq, g, halves, true_q, absolute_mask, min_counts))
        for fit in fitted:
            stage = fit(q, guesses)
            if stage is None:
                continue
            stages.append(stage)
            a, b = _stage_factors(stage, event_index, x, y, v)
            q = a * q + b
            new_guesses = a.mean() * guesses + b.mean() if stage["kind"] == "global" else guesses
            found = _whole_apexes(q, new_guesses, halves, min_counts)
            guesses = np.where(np.isfinite(found), found, new_guesses)
    return stages


# --------------------------------------------------------------------------- selection

def _score(stages, q, event_index, x, y, v, refs, guesses_q, score_kwargs):
    calibrated = _apply_stages(stages, q, event_index, x, y, v) ** 2
    report = evaluate_calibration(calibrated, x, y, refs, guesses={r.name: g**2 for r, g in zip(refs, guesses_q)},
                                  **score_kwargs)
    return calibration_score(report)


def _cross_validated(config, data, halves_mask, refs, guesses, halves, true_q, absolute_mask, min_counts,
                     score_kwargs):
    q, event_index, x, y, v = data
    scores = []
    for fit_mask in (halves_mask, ~halves_mask):
        train = np.flatnonzero(fit_mask)
        test = np.flatnonzero(~fit_mask)
        stages = _fit_model(q[train], event_index[train], x[train], y[train], v[train], guesses, halves, true_q,
                            absolute_mask, config, min_counts)
        moved = _apply_stages(stages, guesses, np.full(len(guesses), np.median(event_index)), np.zeros(len(guesses)),
                              np.zeros(len(guesses)), np.full(len(guesses), np.median(v[np.isfinite(v)])))
        scores.append(_score(stages, q[test], event_index[test], x[test], y[test], v[test], refs, moved, score_kwargs))
    return np.asarray(scores, dtype=float)


def _selection_steps(config):
    """Ordered groups of alternatives tried by the greedy held-out selection."""
    yield "drift", [replace(config, drift="scale"), replace(config, drift="offset")]
    yield "detector", [replace(config, detector="quadratic"), replace(config, detector="cubic")]
    yield "detector_offset", [replace(config, detector_offset=True)]
    yield "voltage_coupling", [replace(config, voltage_coupling=True, voltage_bands=2)]
    yield "voltage_bands", [replace(config, voltage_bands=3)]
    yield "passes", [replace(config, passes=2)]


def _select(data, halves_mask, refs, guesses, halves, true_q, absolute_mask, min_counts, score_kwargs, min_gain):
    """Greedy forward selection of term groups by paired held-out scores.

    Every configuration is fitted on each half and scored on the other, giving
    two held-out scores. A group is kept when it improves the score on both
    halves and its mean gain exceeds both ``min_gain`` and the noise of the
    gain, the difference between the gains on the two halves.
    """
    def cv(config):
        return _cross_validated(config, data, halves_mask, refs, guesses, halves, true_q, absolute_mask, min_counts,
                                score_kwargs)

    current = SqrtMassConfig()
    current_scores = cv(current)
    log = [{"group": "base", "choice": "absolute", "score": float(current_scores.mean()),
            "noise": float(abs(np.diff(current_scores)[0])), "current": float(current_scores.mean()),
            "accepted": True}]
    for group, _ in _selection_steps(current):
        if group in ("detector_offset", "voltage_coupling") and current.detector == "off":
            continue
        if group == "voltage_bands" and not current.voltage_coupling:
            continue
        best = None
        for candidate in dict(_selection_steps(current))[group]:
            scores = cv(candidate)
            gains = current_scores - scores
            noise = float(abs(gains[0] - gains[1]))
            log.append({"group": group, "choice": getattr(candidate, group), "score": float(scores.mean()),
                        "noise": noise, "current": float(current_scores.mean()), "accepted": False})
            if best is None or scores.mean() < best[0].mean():
                best = (scores, gains, noise, candidate, len(log) - 1)
        if best and np.all(best[1] > 0) and best[1].mean() > max(min_gain, best[2]):
            current_scores, current = best[0], best[3]
            log[best[4]]["accepted"] = True
    return current, log


# --------------------------------------------------------------------------- public API

def default_uniformity_windows(refs, pad=0.02):
    """One window spanning the absolute references (falls back to all)."""
    mq = [r.mq for r in refs if r.absolute] or [r.mq for r in refs]
    return [("references", min(mq) * (1 - pad), max(mq) * (1 + pad))]


def _reject_misidentified(refs, mc_apexes, max_offset_ppm):
    """Indices of absolute references whose apex is far from the others' common offset.

    In a roughly calibrated run every absolute reference sits within a few
    thousand ppm of its m/q, with a smooth mass dependence. One that deviates by
    more than ``max_offset_ppm`` from the median offset is a different peak
    (misidentified, or absent from this specimen) and must not enter any stage.
    """
    errors = np.array([(a / r.mq - 1) * 1e6 if r.absolute and np.isfinite(a) else np.nan
                       for r, a in zip(refs, mc_apexes)])
    if np.count_nonzero(np.isfinite(errors)) < 3:
        return []
    median = np.nanmedian(errors)
    return [k for k, e in enumerate(errors) if np.isfinite(e) and abs(e - median) > max_offset_ppm]


def _initial_guesses(mc, refs, search_ppm, window_fwhm, min_counts):
    guesses, halves, apexes = [], [], []
    for ref in refs:
        width = search_ppm * (2.0 if not ref.absolute else 1.0)
        profile = peak_profile(mc, ref.mq, ref.mq * width * 1e-6, min_counts=min_counts)
        apex, fwhm = profile["apex"], profile["fwhm"]
        apexes.append(apex)
        if not np.isfinite(apex):
            guesses.append(np.nan)
            halves.append(np.nan)
            continue
        fwhm = fwhm if np.isfinite(fwhm) else ref.mq * 5e-3
        half_m = float(np.clip(window_fwhm * fwhm, ref.mq * 1e-3, ref.mq * 6e-3))
        guesses.append(np.sqrt(apex))
        halves.append(half_m / (2 * np.sqrt(apex)))
    return np.array(guesses), np.array(halves), np.array(apexes)


def calibrate_sqrt_mass(mc, x_det, y_det, voltage, references, *, mode="detailed", relative_only=(), config=None,
                        block_size=50_000, selection_max_events=6_000_000, min_peak_counts=200, search_ppm=6000.0,
                        window_fwhm=0.6, min_gain=0.002, score_kwargs=None, evaluate=False, random_state=0,
                        max_reference_offset_ppm=2500.0):
    """Fit and apply the sqrt(m/q) multi-reference calibration to arrays in acquisition order.

    ``references`` are identified peaks (``{name: mq}``, pairs or
    ``Reference``); names in ``relative_only`` serve only as relative targets.
    The input must already be roughly calibrated: every reference within
    about +-0.3 FWHM of its true m/q. ``mode`` is 'fast', 'detailed' (held-out
    selection) or 'custom' (use ``config`` as given). Returns a
    ``SqrtMassResult``; rows that are not finite positive pass through unchanged.
    """
    mc = np.asarray(mc, dtype=float)
    n = mc.size
    x = np.asarray(x_det, dtype=float) if x_det is not None else np.full(n, np.nan)
    y = np.asarray(y_det, dtype=float) if y_det is not None else np.full(n, np.nan)
    v = np.asarray(voltage, dtype=float) if voltage is not None else np.full(n, np.nan)
    if not (x.size == y.size == v.size == n):
        raise CalibrationInputError("mc, x_det, y_det and voltage must have the same length")
    if mode not in ("fast", "detailed", "custom"):
        raise CalibrationInputError("mode must be 'fast', 'detailed' or 'custom'")
    refs = as_references(references, relative_only)
    ok = np.isfinite(mc) & (mc > 0)
    idx = np.flatnonzero(ok)
    guesses, halves, apexes = _initial_guesses(mc[ok], refs, search_ppm, window_fwhm, min_peak_counts)
    found = np.isfinite(guesses)
    rejected = [refs[k].name for k in _reject_misidentified(refs, apexes, max_reference_offset_ppm)]
    found &= np.array([r.name not in rejected for r in refs])
    missing = [r.name for r, g in zip(refs, guesses) if not np.isfinite(g)]
    if not np.any(found):
        raise CalibrationInputError("No reference peak found near its m/q; calibrate roughly first")
    refs = [r for r, f in zip(refs, found) if f]
    guesses, halves = guesses[found], halves[found]
    true_q = np.sqrt([r.mq for r in refs])
    absolute_mask = np.array([r.absolute for r in refs])
    q = np.sqrt(mc[ok])
    xs, ys, vs = x[ok], y[ok], v[ok]
    has_positions = np.count_nonzero(np.isfinite(xs) & np.isfinite(ys)) >= min_peak_counts
    score_kwargs = dict({"n_chunks": 8, "uniformity_windows": default_uniformity_windows(refs) if has_positions else (),
                         "uniformity_grid": 8, "uniformity_min_events": max(2000, len(q) // 400),
                         "min_counts": min_peak_counts}, **(score_kwargs or {}))
    selection = []
    if mode == "fast":
        config = SqrtMassConfig(detector="cubic" if has_positions else "off",
                                detector_offset=int(np.count_nonzero(found)) >= 3)
    elif mode == "detailed":
        sub = np.arange(len(q))
        if len(q) > selection_max_events:
            blocks = np.unique(idx // block_size)
            rng = np.random.default_rng(random_state)
            chosen = rng.choice(blocks, size=max(2, int(selection_max_events // block_size)), replace=False)
            sub = np.flatnonzero(np.isin(idx // block_size, chosen))
        data = (q[sub], idx[sub].astype(float), xs[sub], ys[sub], vs[sub])
        halves_mask = interleaved_halves(idx[sub].max() + 1, block_size)[idx[sub]]
        config, selection = _select(data, halves_mask, refs, guesses, halves, true_q, absolute_mask, min_peak_counts,
                                    score_kwargs, min_gain)
        if not has_positions:
            config = replace(config, detector="off")
    elif config is None:
        raise CalibrationInputError("mode='custom' needs a SqrtMassConfig")
    stages = _fit_model(q, idx.astype(float), xs, ys, vs, guesses, halves, true_q, absolute_mask, config,
                        min_peak_counts)
    calibrated = mc.copy()
    calibrated[ok] = _apply_stages(stages, q, idx.astype(float), xs, ys, vs) ** 2
    model = {"version": MODEL_VERSION, "mode": mode, "config": asdict(config), "stages": stages,
             "references": [{"name": r.name, "mq": r.mq, "absolute": r.absolute} for r in refs],
             "rejected_references": rejected, "missing_references": missing,
             "n_events": int(n), "formula": "mc_cal = (A * sqrt(mc) + B)**2, stages applied in order"}
    result = SqrtMassResult(calibrated=calibrated, model=model, selection=selection)
    if evaluate:
        windows = default_uniformity_windows(refs) if has_positions else ()
        result.report_before = evaluate_calibration(mc, x, y, refs, uniformity_windows=windows,
                                                    min_counts=min_peak_counts)
        result.report_after = evaluate_calibration(calibrated, x, y, refs, uniformity_windows=windows,
                                                   min_counts=min_peak_counts)
    return result


def apply_sqrt_mass_model(model, mc, x_det, y_det, voltage):
    """Replay a fitted model on the same events (same order and count as the fit)."""
    if model.get("version") != MODEL_VERSION:
        raise CalibrationInputError(f"Unsupported sqrt-mass model version {model.get('version')!r}")
    mc = np.asarray(mc, dtype=float)
    if mc.size != model["n_events"]:
        raise CalibrationInputError("The model was fitted on a different number of events")
    ok = np.isfinite(mc) & (mc > 0)
    idx = np.flatnonzero(ok).astype(float)
    x = np.asarray(x_det, dtype=float)[ok]
    y = np.asarray(y_det, dtype=float)[ok]
    v = np.asarray(voltage, dtype=float)[ok]
    out = mc.copy()
    out[ok] = _apply_stages(model["stages"], np.sqrt(mc[ok]), idx, x, y, v) ** 2
    return out


def sqrt_mass_calibration(variables, references, *, mode="detailed", relative_only=(), **kwargs):
    """Calibrate ``variables.mc_calib`` with the sqrt(m/q) multi-reference model and record provenance."""
    mc = np.asarray(variables.get_calibration_array("mc"), dtype=float)
    result = calibrate_sqrt_mass(mc, variables.dld_x_det, variables.dld_y_det, variables.dld_high_voltage,
                                 references, mode=mode, relative_only=relative_only, **kwargs)
    variables.mc_calib = result.calibrated
    from pyccapt.calibration.core.calibration_metadata import record_step, vector_digest
    record_step(variables, "sqrt_mass_multireference", status="working", model=result.model, parameters={
        "mode": mode, "selection": result.selection, "relative_only": list(relative_only),
        "output_sha256": vector_digest(result.calibrated)})
    return result
