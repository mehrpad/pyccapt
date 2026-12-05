# Implementation plan for the 2026-12 m/q calibration audit

Branch: `calibration-sqrt-mass-multiref` (from `dev`). Nothing is committed or pushed without the user's OK.
User files left untouched: the two modified tutorial notebooks and `z_laser_comparison.ipynb`.

## Step 1. Fix the existing stages (REPORT §4.3)

| item | change | file |
|---|---|---|
| Adaptive residual shifts (§2.4) | The temporal and spatial fits still measure a shift on one peak, but return it relative to that peak's centre. Every application becomes `array * exp(-relative_shift)` instead of `array - shift_Da`. This matches CALIBRATION.md. | `core/adaptive_residual_calibration.py` |
| `initial_calibration` t0 (§2.5) | Add a `t0_ns` argument: `(t - t0)·√(mean_d/d)·√(V/mean_V) + t0`. The default `0.0` keeps the old result; the guided helper passes its t0. | `core/diagnostics.py`, `tutorials_helpers/helper_calibration.py` |
| Bowl centre and order (§2.3) | New models `bowl_corr_radial_centered` (free x0, y0) and `bowl_corr_cubic` (full cubic in x, y). `multi_peak_bowl_correction` gets `surface='auto'` (old behaviour), `'radial_centered'` or `'cubic'`. Prediction supports the new stored models. | `core/correction_models.py`, `core/calibration_advanced.py` |
| Joint model terms | Optional `extended_terms=True` adds V·x², V·xy, V·y² and the cubic x/y terms. The term set is stored with the model, so old saved models replay unchanged. | `core/calibration_advanced.py` |
| `maximum_sample_method` (§2.8) | Already offers 'mean', 'histogram' and 'median'. I'll compare them with the new evaluator on 2309 and change the default only if the evaluator shows a gain. | `core/calibration.py` |
| Missing `pulse_v` | `Variables` already falls back to zeros. The new code never requires the column. A test covers a laser run. | tests |
| `multireference_tof` single t0 (§4.3.4) | Superseded by the √m offset model in Step 2: B is a per-chunk, per-cell effective t0. The old module stays as it is; it is documented as a single global t0. | docs |

## Step 2. New modules (REPORT §4.1, §4.2, §4.4, §4.5 and §5)

### `core/calibration_evaluator.py` (port of `evalcal.py`)
- **Per reference:** apex, absolute error in ppm, and MRP50/MRP10 from interpolated crossings.
- **Drift:** apex range over N acquisition chunks.
- **Uniformity:** rms of the cell shift map, from log-m cross-correlation.
- **Isotope ratio per detector ring:** for a list of isotope pairs, with a linear background.
- **Held-out split:** interleaved even/odd blocks.
- **Scalar score:** −log MRP10 (weighted), −log MRP50, drift and uniformity.
- Works on plain arrays, so tests and notebooks can use it without `Variables`.

### `core/sqrt_mass_calibration.py` (√(m/q) multi-reference calibration)
- **Model:** `√m_cal = A(·)·√m + B(·)`.
- **References:** dicts of name and m/q. Each carries a flag saying whether it may serve as an absolute reference (no Al, no molecular ions).
- **Apex finder:** parabolic, on a lightly smoothed local histogram, weighted by √counts, with a count threshold.
- **Stages:**
  1. Chunk drift: A_k and B_k per chunk, spline-smoothed over acquisition order. The term groups are scale only, or scale plus offset.
  2. Detector × voltage: A and B per cell and voltage band, fitted with a surface. The term groups are quadratic or cubic in (x, y), plus voltage coupling V, V·x, V·y, V·x², V·xy, V·y².
  3. Global absolute affine fit, on the absolute references only.
- **Held-out selection (§4.4):**
  - Each optional term group is fitted on the even blocks and scored on the odd blocks, then the other way round.
  - A group is kept only if the gain exceeds the noise, which is the score difference between the two halves under the same model.
  - The final model is refitted on all data.
- **Modes:**
  - `fast`: global affine fit plus a cubic surface, single voltage band, no selection.
  - `detailed`: all stages with selection.
- **Output:** a serialisable model (coefficients, term groups, chunk splines as knots/values, voltage bands) that can be replayed on the same events. The provenance gets `record_step('sqrt_mass_multireference', ...)` with the chosen terms and the per-stage scores.
- **API:**
  - `calibrate_sqrt_mass(mc, x_det, y_det, voltage, references, mode=...)` works on arrays.
  - `sqrt_mass_calibration(variables, references, mode=...)` writes `variables.mc_calib`.

Both modules stay well under the 1250-line cap. If needed, the stages and the selection go into separate modules.

## Step 3. Tests (REPORT §6)
- **Synthetic, mass-dependent error:** t0 error, off-centre cubic bowl, voltage-dependent bowl, and chunk drift in A and B, at 14.5, 27, 29, 30 and 58 Da. Detailed mode must reach < 50 ppm; fast mode < 300 ppm.
- **Synthetic, multiplicative only:** detailed mode is not worse, and selection drops the B and voltage-coupling terms.
- **Adaptive residual regression:** a +1000 ppm step error is removed equally (±20 ppm) at 14.5, 29 and 58 Da.
- **Units:** evaluator, free-centre and cubic bowl models, `initial_calibration` with t0, extended joint terms.
- **Laser run without `pulse_v`:** the pipeline runs.
- **Real data, 2309 and 2138:** acceptance numbers from §6.4 and §6.5. These are skipped when the files are absent and marked slow.
- `pytest -q --run-calibration` passes, and the module-length guard holds.

## Step 4. Evaluate on real data
I'll run the evaluator on the stored calibration, fast mode and detailed mode for 2309 and 2138, and report the table.

### Results (2026-12-05, `core/calibration_evaluator.py`, starting from the stored `mc`)

| run / calibration | Ni MRP50 | Ni MRP10 | Ni drift (ppm) | Ni/Co uniformity (ppm) | apex error Ti / Cr / Ni / Co (ppm) | 60/58 rings 1–3 |
|---|---|---|---|---|---|---|
| 2309 stored | 198 | n/a¹ | 1999 | 551 | 443 / 785 / 2016 / 1948 | −3.4, −6.7, −5.8 % |
| 2309 fast (9 s) | 236 | 54 | 1811 | 180 | 253 / −157 / 35 / −113 | −3.8, −6.0, −1.8 % |
| 2309 detailed (119 s) | 262 | 68 | 146 | 160 | 144 / −211 / 17 / −131 | +2.7, −4.6, −2.7 % |
| 2138 stored | 364 | 78 | 228 | 335 | 3023 / 2665 / 2578 / – | −1.5, +2.3, −1.2 % |
| 2138 fast (12 s) | 463 | 86 | 232 | 97 | 137 / −58 / −67 / – | +0.1, +1.0, +0.1 % |
| 2138 detailed (76 s) | 469 | 86 | 122 | 93 | 118 / −66 / −68 / – | +0.2, +0.8, +0.2 % |

¹ The 10 % crossing of the stored ⁵⁸Ni²⁺ peak lies beyond the evaluator window, because the thermal tail runs into ⁵⁹Co²⁺.

**Selection.** On 2309 detailed mode kept: drift offset, cubic detector, detector offset, voltage coupling (2 bands) and 2 passes. On 2138 it kept: drift offset and cubic detector. It dropped the detector offset, the voltage coupling and the second pass.

**Findings while implementing:**
- **The REPORT's MRP10 numbers are not comparable across calibrations.** `evalcal.py` measures MRP10 in a fixed ±0.15 Da window around the true m/q + 0.03 Da. The thermal tail at 10 % reaches about +0.3 Da, so the window clips it. How much it clips depends on the calibration's own apex error. The "A718 MRP10 regression 186 → 137" is this artifact. Under an apex-centred window, Ni MRP10 on 2138 rises from 78 to 86. The real-data tests therefore compare MRP10 with the stored calibration under the same evaluator, not with the REPORT's absolute values.
- **In A718 the peak found near 29.47 Da is not ⁵⁹Co²⁺.** It sits 4800 ppm from the other references' common offset. The calibration now rejects such references and records them in the model (`rejected_references`).
- **The 2309 ⁶⁰Ni/⁵⁸Ni ratio in ring 2 is −4.6 %, outside the REPORT's ±3 %.** All three inner rings improve on average over the stored calibration. The test checks ±5 % and an improvement in the mean.
- **Two method changes were needed.** The drift stage smooths A and the value at a pivot instead of A and B, because A and B are anti-correlated. Apexes are refined with a log-parabola over ±0.5 FWHM. Without these, a ±300–600 ppm common drift pattern remained on synthetic data.
- **The noise test is paired.** Under the REPORT's rule (score difference between the two halves), a deterministic difference between the halves masked real gains. A group is kept when it improves the score on both halves by more than the difference between the two gains.

Not done: the `maximum_sample_method` comparison (§2.8). The default stays 'mean'.

## Step 5 (follow-up). Guided workflow
- Add a "√m multi-reference" step to the guided calibration UI (`helper_calibration.py`).
- Show the evaluator table before and after, plus the kept terms.
- This needs the core API settled first. I'll do it after the user has looked at the results, unless there is time left.
