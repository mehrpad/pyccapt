"""Diagnostic plotting helpers for calibration workflows."""

from __future__ import annotations

from copy import copy

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from pyccapt.calibration.core.exceptions import CalibrationInputError
from pyccapt.calibration.core.validation import ensure_choice, ensure_positive
from pyccapt.calibration.path_utils import save_figure

def plot_fdm(x, y, variables, save, bins_s, index_fig, figure_size=(5, 4)):
    """Plot a field desorption map from detector hit coordinates."""
    fig1, ax1 = plt.subplots(figsize=figure_size, constrained_layout=True)

    fdm, xedges, yedges = np.histogram2d(x, y, bins=bins_s)

    ax1.set_xlabel(r"$X_{det} (cm)$", fontsize=10)
    ax1.set_ylabel(r"$Y_{det} (cm)$", fontsize=10)

    cmap = copy(plt.cm.plasma)
    cmap.set_bad(cmap(0))
    pcm = ax1.pcolormesh(xedges, yedges, fdm.T, cmap=cmap, norm=colors.LogNorm(), rasterized=True)
    fig1.colorbar(pcm, ax=ax1, pad=0)

    if save:

        save_figure(
            fig1,
            directory=variables.result_path,
            stem=f"fdm_{index_fig}",
            formats=("png", "pdf"),
            dpi=600,
        )
    plt.show()

def initial_calibration(data, flight_path_length, t0_ns=0.0):
    """Compute initial time-of-flight calibration factors.

    The flight-path and voltage factors scale the true flight time
    ``t - t0``, not the raw time: ``(t - t0) * factor + t0``. Scaling raw
    ``t`` leaves an error of about ``t0 / t * (1 - factor)``, which grows
    towards the detector edge and is larger for light ions. ``t0_ns`` is the
    instrument time offset; the default 0.0 reproduces the previous result.

    Partial-recovered rows (NaN x_det / y_det) yield NaN ``d_values``;
    using ``np.mean(d_values)`` would then poison every row's flight-path
    factor. Average finite distances from the position-capable subset,
    and pass rows with unavailable positions through with a
    finite per-ion factor of 1.0 so their uncalibrated t survives.
    """
    flight_path_length = ensure_positive(flight_path_length, field_name="flight_path_length")
    t0_ns = float(t0_ns)
    if not np.isfinite(t0_ns):
        raise CalibrationInputError("t0_ns must be finite")
    v_dc = data["high_voltage (V)"].to_numpy(dtype=float)
    t_values = data["t (ns)"].to_numpy(dtype=float)
    x_det = data["x_det (cm)"].to_numpy() * 10
    y_det = data["y_det (cm)"].to_numpy() * 10
    d_values = x_det**2 + y_det**2 + flight_path_length**2

    finite_distance = np.isfinite(d_values)
    mean_d = float(np.mean(d_values[finite_distance])) if np.any(finite_distance) else float(flight_path_length**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        init_flight_path_factor = np.where(
            np.isfinite(d_values),
            np.sqrt(mean_d / d_values),
            1.0,  # partials: identity factor (no spatial correction)
        )
    valid_voltage = np.isfinite(v_dc) & (v_dc > 0)
    if not np.any(valid_voltage):
        raise CalibrationInputError("Initial calibration requires at least one finite positive voltage")
    # A bad voltage invalidates only its own row, never the normalization of
    # every valid event. Keep unavailable results explicit for downstream masks.
    init_voltage_factor = np.full(v_dc.shape, np.nan, dtype=float)
    init_voltage_factor[valid_voltage] = np.sqrt(v_dc[valid_voltage] / np.mean(v_dc[valid_voltage]))
    return (t_values - t0_ns) * init_flight_path_factor * init_voltage_factor + t0_ns

def _plot_scatter(x_values, y_values, x_label, y_label, variables, save, stem, fig_size):
    """Plot and optionally save a detector-vs-signal scatter view."""
    fig, axis = plt.subplots(figsize=fig_size, constrained_layout=True)
    plt.scatter(x_values, y_values, color="blue", label=r"$t$", s=1)
    axis.set_xlabel(x_label, fontsize=10)
    axis.set_ylabel(y_label, fontsize=10)
    plt.grid(alpha=0.3, linestyle="-.", linewidth=0.4)
    if save:

        save_figure(
            fig,
            directory=variables.result_path,
            stem=stem,
            formats=("png", "pdf"),
            dpi=600,
        )
    plt.show()

def plot_selected_statistic(variables, bin_fdm, index_fig, calibration_mode, save, fig_size=(5, 4)):
    """Plot detector and voltage statistics for the currently selected peak range."""
    ensure_choice(calibration_mode, field_name="calibration_mode", allowed=["tof", "mc"])
    ensure_positive(bin_fdm, field_name="bin_fdm")

    left_edge, right_edge = variables.get_calibration_peak_range(calibration_mode)
    print("Selected tof are: (%s, %s)" % (left_edge, right_edge))
    mask_temporal = variables.build_calibration_mask(calibration_mode)

    x = variables.dld_x_det[mask_temporal]
    y = variables.dld_y_det[mask_temporal]
    dld_high_voltage = variables.dld_high_voltage[mask_temporal]
    t_values = variables.get_calibration_array(calibration_mode)[mask_temporal]

    if len(x) == 0:
        raise CalibrationInputError("Selected peak contains no detector points")

    bins = [bin_fdm, bin_fdm]
    plot_fdm(x, y, variables, save, bins, index_fig)

    sample_count = min(len(x), 1000)
    mask = np.random.randint(0, len(x), sample_count)
    y_label = "tof" if calibration_mode == "tof" else "mc"

    _plot_scatter(
        dld_high_voltage[mask],
        t_values[mask],
        x_label="Voltage (V)",
        y_label=y_label,
        variables=variables,
        save=save,
        stem=f"v_t_{index_fig}",
        fig_size=fig_size,
    )
    _plot_scatter(
        x[mask],
        t_values[mask],
        x_label=r"$X_{det} (cm)$",
        y_label=y_label,
        variables=variables,
        save=save,
        stem=f"x_t_{index_fig}",
        fig_size=fig_size,
    )
    _plot_scatter(
        y[mask],
        t_values[mask],
        x_label=r"$Y_{det} (cm)$",
        y_label=y_label,
        variables=variables,
        save=save,
        stem=f"y_t_{index_fig}",
        fig_size=fig_size,
    )

__all__ = ["plot_fdm", "initial_calibration", "plot_selected_statistic"]
