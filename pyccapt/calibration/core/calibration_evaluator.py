"""Score a calibrated m/q array on several identified reference peaks.

The scores judge a calibration on more than the peak it was fitted to:

* per reference: apex, absolute error (ppm), MRP50 and MRP10 (m / full width at
  half and at tenth maximum, with interpolated crossings);
* drift: range of a peak's apex over acquisition chunks (ppm);
* detector uniformity: rms of the detector-cell shift map (ppm), from a
  cross-correlation of each cell's log(m/q) spectrum against the whole run;
* isotope consistency: ratio of two isotopes per detector ring, against nature.

``interleaved_halves`` splits events into even and odd acquisition blocks for
held-out scoring, and ``calibration_score`` turns a report into one number
(lower is better) for model selection. The functions take plain arrays and do
not touch shared calibration state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyccapt.calibration.core.exceptions import CalibrationInputError

LOG_STEP = 25e-6          # bin width in ln(m/q) for the uniformity spectra: 25 ppm


@dataclass(frozen=True)
class Reference:
    """An identified peak: ``mq`` is the true mass-to-charge (Da).

    ``absolute=False`` marks a reference that may only serve as a relative
    target (e.g. Al, whose energy deficit shifts its apex away from its true
    m/q, or molecular ions).
    """
    name: str
    mq: float
    absolute: bool = True

    def __post_init__(self):
        if not np.isfinite(self.mq) or self.mq <= 0:
            raise CalibrationInputError(f"Reference {self.name!r} needs a positive finite m/q")


def as_references(references, relative_only=()):
    """Normalise references: a ``{name: mq}`` mapping, ``(name, mq)`` pairs or ``Reference`` objects."""
    if isinstance(references, dict):
        references = list(references.items())
    out = []
    for item in references:
        if isinstance(item, Reference):
            out.append(item)
        else:
            name, mq = item[0], float(item[1])
            out.append(Reference(str(name), mq, absolute=str(name) not in set(relative_only)))
    if not out:
        raise CalibrationInputError("At least one reference peak is required")
    return out


def interleaved_halves(n_events, block_size=50_000):
    """Boolean mask of the even acquisition blocks; its complement is the odd half."""
    block_size = max(1, int(block_size))
    return (np.arange(int(n_events)) // block_size) % 2 == 0


def _crossing(centers, hist, peak_index, level, side):
    """Interpolated position where ``hist`` falls below ``level`` going ``side`` (+1/-1) from the peak."""
    j = peak_index
    while 0 < j < len(hist) - 1 and hist[j] > level:
        j += side
    k = j - side
    if hist[k] == hist[j]:
        return centers[j]
    frac = (hist[k] - level) / (hist[k] - hist[j])
    return centers[k] + frac * (centers[j] - centers[k])


def refine_apex(local, center, fwhm, n_bins=15):
    """Apex from a weighted parabola fitted to log counts within +-0.5 FWHM of ``center``.

    The top of a peak is close to Gaussian; fitting the log of the counts over
    the upper half of the peak is far less sensitive to histogram noise than
    the highest bin of a coarse histogram. Falls back to ``center``.
    """
    if not np.isfinite(fwhm) or fwhm <= 0:
        return float(center)
    half = 0.5 * fwhm
    edges = np.linspace(center - half, center + half, int(n_bins) + 1)
    counts = np.histogram(local, edges)[0].astype(float)
    good = counts > 0
    if np.count_nonzero(good) < 5:
        return float(center)
    mids = 0.5 * (edges[:-1] + edges[1:])
    p = np.polyfit(mids[good] - center, np.log(counts[good]), 2, w=np.sqrt(counts[good]))
    if p[0] >= 0:
        return float(center)
    shift = -p[1] / (2 * p[0])
    return float(center + shift) if abs(shift) < half else float(center)


def _histogram_crossing(centers, hist, peak_index, level, side):
    """Interpolated position where ``hist`` falls below ``level`` going ``side``; NaN if it never does."""
    j = peak_index
    while 0 <= j < len(hist) and hist[j] > level:
        j += side
    if j < 0 or j >= len(hist):
        return np.nan
    return _crossing(centers, hist, peak_index, level, side)


def peak_profile(values, guess, half_width, step=None, smooth=5, min_counts=200, tail_factor=3.0):
    """Apex and full widths at 1/2 and 1/10 of the maximum of the peak near ``guess``.

    The apex is searched within ``guess +- half_width``. The widths are then
    measured in a window centred on that apex, ``[apex - 1.5 half_width,
    apex + tail_factor * half_width]``: thermal tails extend to high m/q, and a
    window centred on the true m/q instead of the apex would clip the tail by
    an amount that depends on the calibration error itself. A width whose
    crossing lies outside the window is NaN, not the window width.
    Returns a dict with ``apex``, ``fwhm``, ``fw10`` and ``counts``.
    """
    values = np.asarray(values, dtype=float)
    local = values[np.abs(values - guess) < half_width]
    result = {"apex": np.nan, "fwhm": np.nan, "fw10": np.nan, "counts": int(local.size)}
    if local.size < min_counts:
        return result
    step = float(step) if step else half_width / 75.0
    kernel = np.ones(int(smooth)) / int(smooth) if smooth > 1 else None

    def histogram(sample, lo, hi):
        edges = np.arange(lo, hi + step / 2, step)
        hist = np.histogram(sample, edges)[0].astype(float)
        return 0.5 * (edges[:-1] + edges[1:]), (np.convolve(hist, kernel, "same") if kernel is not None else hist)

    centers, hist = histogram(local, guess - half_width, guess + half_width)
    i = int(np.argmax(hist))
    coarse_fwhm = _crossing(centers, hist, i, 0.5 * hist[i], 1) - _crossing(centers, hist, i, 0.5 * hist[i], -1)
    apex = refine_apex(local, centers[i], coarse_fwhm)
    lo, hi = apex - 1.5 * half_width, apex + float(tail_factor) * half_width
    centers, hist = histogram(values[(values > lo) & (values < hi)], lo, hi)
    i = int(np.argmin(np.abs(centers - apex)))
    i = max(0, min(len(hist) - 1, i - 2 + int(np.argmax(hist[max(0, i - 2):i + 3]))))
    top = hist[i]
    result["apex"] = float(apex)
    result["fwhm"] = float(_histogram_crossing(centers, hist, i, 0.5 * top, 1)
                           - _histogram_crossing(centers, hist, i, 0.5 * top, -1))
    result["fw10"] = float(_histogram_crossing(centers, hist, i, 0.1 * top, 1)
                           - _histogram_crossing(centers, hist, i, 0.1 * top, -1))
    return result


def chunk_apexes(values, guess, half_width, n_chunks=12, min_counts=200):
    """Apex of the peak in each of ``n_chunks`` equal-size acquisition chunks."""
    values = np.asarray(values, dtype=float)
    return np.array([peak_profile(c, guess, half_width, min_counts=min_counts)["apex"]
                     for c in np.array_split(values, max(1, int(n_chunks)))])


def drift_ppm(values, guess, half_width, n_chunks=12, min_counts=200):
    """Range of the apex over acquisition chunks, in ppm of the apex."""
    apexes = chunk_apexes(values, guess, half_width, n_chunks, min_counts)
    apexes = apexes[np.isfinite(apexes)]
    if apexes.size < 2:
        return np.nan
    return float((apexes.max() - apexes.min()) / np.median(apexes) * 1e6)


def log_spectrum(log_values, lo, hi, step=LOG_STEP, smooth=5):
    """Smoothed histogram of ln(m/q) on [ln lo, ln hi) with bins of ``step``."""
    edges = np.arange(np.log(lo), np.log(hi), step)
    hist = np.histogram(log_values, edges)[0].astype(float)
    return np.convolve(hist, np.ones(smooth) / smooth, "same") if smooth > 1 else hist


def spectrum_shift(spectrum, reference, max_lag=80, step=LOG_STEP):
    """Relative shift (ln units) of ``spectrum`` against ``reference``: peak of the normalised cross-correlation."""
    a = (spectrum - spectrum.mean()) / (spectrum.std() + 1e-12)
    b = (reference - reference.mean()) / (reference.std() + 1e-12)
    n = len(a)
    lags = np.arange(-int(max_lag), int(max_lag) + 1)
    cc = np.array([np.dot(a[max(0, k):n + min(0, k)], b[max(0, -k):n - max(0, k)]) for k in lags])
    i = int(np.clip(np.argmax(cc), 1, len(cc) - 2))
    den = cc[i - 1] - 2 * cc[i] + cc[i + 1]
    return float((lags[i] + (0.5 * (cc[i - 1] - cc[i + 1]) / den if den < 0 else 0.0)) * step)


def detector_cells(x, y, grid):
    """Cell index (ix, iy) of every event on a ``grid`` x ``grid`` square over the detector radius."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    radius = np.nanmax(np.hypot(x, y))
    edges = np.linspace(-radius, radius, int(grid) + 1)
    ix = np.clip(np.digitize(x, edges) - 1, 0, int(grid) - 1)
    iy = np.clip(np.digitize(y, edges) - 1, 0, int(grid) - 1)
    return ix, iy


def uniformity_map(values, x, y, lo, hi, grid=10, min_events=8000):
    """Relative shift (ln units) of every detector cell's spectrum in [lo, hi] against the whole run.

    Returns ``(rms_ppm, cells)`` where ``cells`` is a list of
    ``(x_mean, y_mean, shift, n_events)``.
    """
    values = np.asarray(values, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    base = np.isfinite(values) & (values > lo) & (values < hi) & np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(base) < min_events:
        return np.nan, []
    log_values = np.log(values[base])
    xb, yb = x[base], y[base]
    reference = log_spectrum(log_values, lo, hi)
    ix, iy = detector_cells(xb, yb, grid)
    cell_id = ix * int(grid) + iy
    order = np.argsort(cell_id, kind="stable")
    bounds = np.searchsorted(cell_id[order], np.arange(int(grid) ** 2 + 1))
    cells = []
    for c in range(int(grid) ** 2):
        members = order[bounds[c]:bounds[c + 1]]
        if members.size >= min_events:
            shift = spectrum_shift(log_spectrum(log_values[members], lo, hi), reference)
            cells.append((float(xb[members].mean()), float(yb[members].mean()), shift, int(members.size)))
    if len(cells) < 2:
        return np.nan, cells
    shifts = np.array([c[2] for c in cells])
    weights = np.array([c[3] for c in cells], dtype=float)
    mean = np.average(shifts, weights=weights)
    return float(np.sqrt(np.average((shifts - mean) ** 2, weights=weights)) * 1e6), cells


def isotope_ratio_by_ring(values, x, y, major_mq, minor_mq, natural_ratio, n_rings=4,
                          window=(-0.10, 0.05), background=((-0.30, -0.24), (-0.22, -0.17)), step=0.005):
    """Deviation (%) of the minor/major count ratio from nature, per detector ring (centre to edge).

    Counts are taken in ``window`` (Da, around each apex) above a linear
    background fitted to two side bands on the low-mass side. A wrong local
    calibration moves counts between overlapping peaks, so this is a
    model-free check of the local calibration.
    """
    values = np.asarray(values, dtype=float)
    radius = np.hypot(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    finite_r = np.isfinite(radius)
    if not np.any(finite_r):
        return [np.nan] * int(n_rings)
    lo = min(major_mq, minor_mq) + background[0][0] - 0.05
    hi = max(major_mq, minor_mq) + window[1] + 0.15
    edges = np.arange(lo, hi, step)
    centers = edges[:-1] + step / 2
    bounds = np.quantile(radius[finite_r], np.linspace(0, 1, int(n_rings) + 1))
    out = []
    for k in range(int(n_rings)):
        sel = finite_r & (radius >= bounds[k]) & (radius <= bounds[k + 1])
        hist = np.histogram(values[sel], edges)[0].astype(float)
        smooth = np.convolve(hist, np.ones(5) / 5, "same")
        counts = {}
        for key, mq in (("major", major_mq), ("minor", minor_mq)):
            near = np.abs(centers - mq) < 0.1
            if not np.any(near) or smooth[near].max() <= 0:
                counts[key] = np.nan
                continue
            apex = centers[near][np.argmax(smooth[near])]
            b1 = (centers >= apex + background[0][0]) & (centers < apex + background[0][1])
            b2 = (centers >= apex + background[1][0]) & (centers < apex + background[1][1])
            win = (centers >= apex + window[0]) & (centers < apex + window[1])
            if not (np.any(b1) and np.any(b2)):
                counts[key] = float(hist[win].sum())
                continue
            x1, y1, x2, y2 = centers[b1].mean(), hist[b1].mean(), centers[b2].mean(), hist[b2].mean()
            counts[key] = float(hist[win].sum() - (y1 + (y2 - y1) / (x2 - x1) * (centers[win] - x1)).sum())
        ratio = counts["minor"] / counts["major"] if counts["major"] and np.isfinite(counts["major"]) else np.nan
        out.append(float(ratio / natural_ratio * 100 - 100))
    return out


def evaluate_calibration(values, x, y, references, *, half_width_ppm=5000.0, n_chunks=12, uniformity_windows=(),
                         uniformity_grid=10, uniformity_min_events=8000, ratio_pairs=(), min_counts=200,
                         guesses=None):
    """Score a calibrated array: per-reference apex/MRP/drift, detector uniformity and isotope ratios.

    ``uniformity_windows`` is a sequence of ``(label, lo, hi)`` Da windows;
    ``ratio_pairs`` a sequence of ``(label, major_mq, minor_mq, natural_ratio)``.
    ``guesses`` optionally maps reference names to the m/q where to search
    their apex (default: the true m/q), e.g. for references with an energy
    deficit that sit far from their true position.
    """
    values = np.asarray(values, dtype=float)
    report = {"references": {}, "uniformity_ppm": {}, "isotope_ratio_pct": {}}
    for ref in as_references(references):
        half = ref.mq * half_width_ppm * 1e-6
        guess = float((guesses or {}).get(ref.name, ref.mq))
        profile = peak_profile(values, guess if np.isfinite(guess) else ref.mq, half, min_counts=min_counts)
        apex = profile["apex"]
        entry = {
            "mq": ref.mq, "absolute": ref.absolute, "counts": profile["counts"], "apex": apex,
            "error_ppm": float((apex / ref.mq - 1) * 1e6) if np.isfinite(apex) else np.nan,
            "mrp50": float(ref.mq / profile["fwhm"]) if profile["fwhm"] and np.isfinite(profile["fwhm"]) else np.nan,
            "mrp10": float(ref.mq / profile["fw10"]) if profile["fw10"] and np.isfinite(profile["fw10"]) else np.nan,
            "drift_ppm": drift_ppm(values, apex, half * 0.8, n_chunks, min_counts) if np.isfinite(apex) else np.nan,
        }
        report["references"][ref.name] = entry
    if x is not None and y is not None:
        for label, lo, hi in uniformity_windows:
            report["uniformity_ppm"][label] = uniformity_map(values, x, y, lo, hi, uniformity_grid,
                                                              uniformity_min_events)[0]
        for label, major, minor, natural in ratio_pairs:
            report["isotope_ratio_pct"][label] = isotope_ratio_by_ring(values, x, y, major, minor, natural)
    return report


def calibration_score(report, score_references=None, w_mrp10=1.0, w_mrp50=0.5, ppm_scale=20_000.0):
    """One number per report, lower is better.

    ``-(w_mrp10 * mean log MRP10 + w_mrp50 * mean log MRP50)`` over
    ``score_references`` (default: all with finite MRP), plus
    ``(mean drift + mean uniformity) / ppm_scale``: with the default 20000,
    1000 ppm of drift weighs as much as a 5 % change in MRP. MRP10 carries the
    largest weight because a calibration can sharpen the top of a peak while
    widening its tails.
    """
    refs = report["references"]
    names = [n for n in (score_references or refs) if n in refs and np.isfinite(refs[n]["mrp10"])
             and np.isfinite(refs[n]["mrp50"])]
    if not names:
        return np.inf
    mrp10 = np.mean([np.log(refs[n]["mrp10"]) for n in names])
    mrp50 = np.mean([np.log(refs[n]["mrp50"]) for n in names])
    drifts = [refs[n]["drift_ppm"] for n in names if np.isfinite(refs[n]["drift_ppm"])]
    uniform = [v for v in report.get("uniformity_ppm", {}).values() if np.isfinite(v)]
    ppm = (np.mean(drifts) if drifts else 0.0) + (np.mean(uniform) if uniform else 0.0)
    return float(-(w_mrp10 * mrp10 + w_mrp50 * mrp50) + ppm / float(ppm_scale))


def format_report(report):
    """Plain-text table of an ``evaluate_calibration`` report."""
    lines = [f"{'reference':>10s} {'apex':>9s} {'err ppm':>8s} {'MRP50':>6s} {'MRP10':>6s} {'drift':>6s} {'counts':>9s}"]
    for name, e in report["references"].items():
        lines.append(f"{name:>10s} {e['apex']:9.4f} {e['error_ppm']:8.0f} {e['mrp50']:6.0f} {e['mrp10']:6.0f} "
                     f"{e['drift_ppm']:6.0f} {e['counts']:9d}")
    for label, value in report.get("uniformity_ppm", {}).items():
        lines.append(f"uniformity {label}: {value:.0f} ppm")
    for label, values in report.get("isotope_ratio_pct", {}).items():
        lines.append(f"ratio {label} by ring: " + ", ".join(f"{v:+.1f}%" for v in values))
    return "\n".join(lines)
