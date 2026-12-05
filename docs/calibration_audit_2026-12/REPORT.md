# PyCCAPT m/q calibration audit: findings and fix plan (2026-12)

This report is for the agent that maintains PyCCAPT's calibration (`pyccapt/calibration/core/*`).
It covers:
- what the current calibration leaves behind on the Titanium (straight flight path, OXCART) runs;
- why the pipeline structure causes it;
- what to change;
- acceptance tests.

The prototype scripts in `scripts/` reproduce every number below. They are research code: read them for the method,
then implement the method properly inside PyCCAPT.

Before starting, read `AGENTS.md`. Calibration modules are capped at 1250 lines, and calibration tests run with
`pytest -q --run-calibration`.

---

## 0. Summary for the implementing agent

1. **Root cause.** Every stage after `initial_calibration` fits one of two kinds of correction on a single peak:
   - a multiplicative factor (voltage, bowl and time drift stages);
   - an additive Da shift (adaptive residual stage).

   The residual errors in the data are not of that form:
   - They depend on mass, roughly ∝ 1/√m, which is the signature of a time offset t0 or an energy deficit.
   - The detector bowl is off-centre, of higher than quadratic order, and changes with voltage.
   - Drift over the run depends on mass. On the same run, Ni drifts 1900–2200 ppm, Ti 3900 ppm and Al
     8700–9900 ppm.
2. **Main fix.** Add a multi-reference calibration in √(m/q) space.
   - The model is `√m_true = A·√m_obs + B`. A is a scale; B is an offset that is equivalent to a time offset.
   - Fit it in three stages: per acquisition chunk, then per detector cell (a cubic surface plus voltage coupling),
     then globally.
   - Fit it to several identified peaks at once, using relative targets.
   - Validate on held-out data: keep a term only if held-out scores improve.
3. **Bug.** `adaptive_residual_calibration.py` applies its shifts as `array - correction` in Da, at lines 566, 582,
   774, 789, 866, 881, 949 and 963.
   - This contradicts `pyccapt/calibration/CALIBRATION.md:106-107`, which says `corrected = observed * exp(shift)`.
   - An additive Da shift measured on one peak is wrong for every other mass.
4. **Bowl model.** `bowl_corr_radial` is centred at (0, 0) and uses only r² and r⁴ terms. On these runs:
   - The fitted bowl centre is at about (0.66, 0.87) cm.
   - A model with a free centre halves the residual.
   - A cubic surface in (x, y) cuts it to about a quarter (§2.3).
5. **Validation.** Today a calibration is judged on the same peak it was fitted to. Add an evaluator (the logic of
   `evalcal.py`) and make it the gate for every model choice (§5). It must score, on all reference peaks and on
   held-out halves:
   - MRP50 and MRP10;
   - absolute apex error;
   - drift;
   - detector uniformity;
   - isotope-ratio consistency.

---

## 1. Data and how to reproduce

| run | file | instrument |
|---|---|---|
| Nimonic 90 | `E:\phaseapt\data\Nimonic90_A718_Oxcart\2309_Dec-16-2024_10-10_NiC1_Nimonic_032.h5` | OXCART / Titanium AP, straight path |
| Alloy 718 | `E:\phaseapt\data\Nimonic90_A718_Oxcart\2138_Aug-12-2024_16-47_NiC4_A718_20_vol_1.h5` | same instrument |

- The HDF5 group is `df`. Its columns are:
  - `x/y/z (nm)`;
  - `mc (Da)`, the stored PyCCAPT calibration, and `mc_uc (Da)`;
  - `high_voltage (V)`, `pulse_v (V)` and `pulse_l (pJ)`;
  - `t (ns)` and `t_c (ns)`;
  - `x_det/y_det (cm)`;
  - `pulse_pi`, `ion_pp` and `start_counter`.
- The A718 file has no `pulse_v` column because it is a laser run. Code must not assume that column exists;
  `t0fit.py` currently crashes on it.
- `mc_uc` is reproduced exactly by `mc_tools.tof2mc` with:
  - t0 = 19 ns;
  - L = 110 mm;
  - V_eff = V + 0.7·V_pulse;
  - α = 1.015 and β = 0.7.

### Scripts (`docs/calibration_audit_2026-12/scripts/`)

| script | what it does | usage |
|---|---|---|
| `e1.py` | Reverse-engineers the stored correction mc/mc_uc: is it separable into f(V)·g(x,y), and where are the apexes relative to the true m/q? | `python e1.py RUN.h5` |
| `e3.py` | Detector-cell shift maps (log-m cross-correlation) per mass window and per voltage half, and which surface terms explain them | `python e3.py RUN.h5` |
| `e4.py` | Peak apexes per acquisition chunk: is the drift a scale, additive, or ∝ 1/√m? | `python e4.py RUN.h5` |
| `t0fit.py` | Tries to measure t0 from raw t in narrow voltage bands; poorly constrained on these data (§2.6) | `python t0fit.py RUN.h5` |
| `detcal.py` | Detector-only correction: a cubic 2-D surface of the cell shift, measured in the 23.5–31 Da window | `python detcal.py RUN.h5 OUT.npy [lo hi]` |
| `calib3.py` | Prototype of the proposed calibration: √m scale + offset, run per chunk, then per cell and voltage, then globally, with relative targets | `python calib3.py RUN.h5 OUT.npy mc [refs]` |
| `evalcal.py` | Evaluator: MRP50/MRP10, apex error, drift, uniformity, ⁶⁰Ni/⁵⁸Ni per detector ring | `python evalcal.py RUN.h5 stored name=OUT.npy ...` |

Each script takes 1–3 minutes on one core for a run of about 10–20 M ions.

---

## 2. Findings (stored `mc` of Nimonic 90 run 2309, unless noted)

### 2.1 The stored correction depends on mass, but every correction stage is multiplicative

- The ratio mc/mc_uc is about:
  - 0.80 at 10–20 Da;
  - 0.82 at 20–60 Da;
  - 0.85 at 60–100 Da.

  A purely multiplicative correction would give one constant ratio.
- So some stage, such as the final reference rescale, already compensates part of a mass-dependent error. The voltage,
  bowl and drift stages cannot represent that error, because each is a single factor fitted on a single peak.
- Absolute apex offsets after the stored calibration:

  | element | offset (ppm) |
  |---|---|
  | Al | +6152 |
  | Ti | +209 to +300 |
  | Cr | +572 |
  | Ni | +1761 |
  | Co | +1695 |

  The error is not a single scale. It grows from Ti to Ni, and Al is an outlier (§2.7).

### 2.2 Drift over the run depends on mass

- Peak drift over the run is 1862–2205 ppm for Ni, about 3900 ppm for Ti and 8700–9900 ppm for Al.
- `e4.py` fits each chunk of about 1 M ions:
  - With `√m_obs = A_k·√m_true + B_k` (a scale plus a t0-like offset), every reference fits to about 100 ppm.
  - With a scale only, which is what `voltage_corr_time_dependent` does, up to 2000 ppm remains.
- So a time-dependent correction needs two parameters per chunk, a scale and a √m offset, fitted to several peaks.

### 2.3 Detector bowl: off-centre, higher order and voltage-dependent

The cell shift maps cross-correlate each cell's log-m spectrum against the whole run on a 12×12 grid (`e3.py` and
`detcal.py`).

| model of the residual cell map | rms remaining (ppm) |
|---|---|
| stored calibration (what PyCCAPT leaves) | 551 |
| PyCCAPT's polar or quadratic-grid form, refitted to the residual | about 410 |
| radial with a free centre (at about 0.66, 0.87 cm) | about 290 |
| full cubic in (x, y) | 120–150 |

- **Mass dependence of the maps:**
  - The Ni map matches the Ti and Cr maps with correlation 0.99 and slope 1.01. The detector term is therefore
    multiplicative across the transition metals, and one surface serves all of them.
  - The Al map correlates only 0.75 with the Ni map, with slope 1.27. This comes from Al's energy deficit (§2.7).
- **Voltage dependence:**
  - The map from the low-voltage half and the map from the high-voltage half correlate only 0.68, with an rms
    difference of 513 ppm.
  - A static bowl cannot fix this; the model needs voltage × surface coupling terms.
- **Gaps in the current models:**
  - `bowl_corr_radial` (`core/correction_models.py:151-169`) assumes a radial bowl centred at (0, 0).
  - The joint model (`calibration_advanced.py:495`) has V·x and V·y terms, but no voltage × quadratic or cubic
    terms and no free centre.

### 2.4 The adaptive residual stage subtracts Da, not ppm

- `_fit_temporal_residual` (`adaptive_residual_calibration.py:345`) and `_fit_spatial_residual` (`:379`) measure a
  shift in Da on one peak template.
- That shift is then applied as `current_array - correction` to all masses (lines listed in §0).
- The resulting error depends on mass. A shift of δ Da measured at 29 Da (Ni²⁺) is a relative shift of δ/29 there,
  but 2δ/29 at 14.5 Da and δ/58 at 58 Da. The stage creates mass-dependent errors itself.
- `CALIBRATION.md:106-107` documents `observed·exp(shift)`. The code and the documentation disagree, and the code is
  wrong.

### 2.5 `initial_calibration` scales raw t without removing t0

- `core/diagnostics.py:39-70` multiplies the raw `t` by the flight-path factor √(mean_d/d). It does not first remove
  the instrument time offset.
- The correct form is `(t − t0)·√(mean_d/d) + t0`.
- With t0 ≈ 19 ns and flight times of about 300–700 ns, the error is about t0/t·(1 − factor):
  - it is small at the detector centre but reaches hundreds of ppm at the edge;
  - it depends on mass, and is larger for light ions.
- Fix this even though t0 itself is uncertain: pass t0 in as a parameter and default it to the instrument value.

### 2.6 t0 is not measured, and these data constrain it poorly

- `mc_uc` uses t0 = 19 ns, and `multireference_tof.py` fits a single global t0.
- `t0fit.py` returns 29 to 65 ns, depending on the voltage band. The only available charge-state pair is Al⁺/Al²⁺:
  ⁵⁴Fe²⁺ (at 27 Da) contaminates it, and Al has its own energy deficit.
- **Recommendation:**
  - Do not trust a fitted t0 unless one of these is available:
    - a clean 1+/2+ pair of a transition metal, such as Cr⁺/Cr²⁺ or Ni⁺/Ni²⁺;
    - a calibrated delay supplied by the instrument.
  - The √m offset term B, fitted per chunk and per cell, absorbs the effective t0 locally. This is what made calib3
    work.

### 2.7 A mass-only calibration cannot fix Al's energy deficit

- On the same run, Al sits at +6152 ppm, it drifts 4–5 times as much as Ni, and its detector map has slope 1.27
  relative to Ni.
- Aluminium evaporates with a different energy deficit. No function of (m, V, x, y, time) alone can fix Al and Ni at
  the same time.
- **Rule:**
  - Al may serve as a relative target in the drift and detector stages, measured against its own whole-run apex.
    This gives a lever arm at low mass.
  - Al must not be an absolute reference. The absolute references here are Ti, Cr, Fe, Co and Ni.

### 2.8 Peak statistic (hypothesis, not yet tested)

- `voltage_corr_main` uses `maximum_sample_method='mean'` by default.
- On peaks with long thermal tails, the segment mean is pulled towards higher m/q. The pull depends on voltage,
  because the tail length changes with voltage.
- Try the apex of a smoothed histogram, or the median within ±FWHM/2, and compare them with the evaluator.

---

## 3. Evaluator scores (`evalcal.py`)

What the columns mean:
- **MRP50 and MRP10:** m/Δm at full width at half maximum and at full width at tenth maximum. Higher is better.
- **Drift:** the range of a peak's apex over the acquisition order, in ppm.
- **Uniformity:** the rms of the detector-cell shift map, in ppm. Lower is better.
- **Ring 60/58:** the deviation of the ⁶⁰Ni/⁵⁸Ni count ratio from natural abundance, from the inner to the outer
  detector ring.

### Nimonic 90 (2309)

| calibration | Ni MRP50 / MRP10 | Ni apex err (ppm) | Ni drift (ppm) | Ti MRP50 / drift | Al MRP50 / MRP10 / drift | uniformity Ni / Ti / Al | ring 60/58 (inner → outer) |
|---|---|---|---|---|---|---|---|
| stored PyCCAPT | 196 / 120 | +1761 | 2205 | 203 / 3753 | 150 / 62 / 8693 | 551 / 562 / 976 | −5.3, −4.5, −3.5, −8.9 % |
| detector only (`detcal`) | 234 / 126 | – | – | 261 / – | – | 153 / 125 / 732 | −2.3, −5.1, −2.2, −9.6 % |
| multiref (`calib3`) | 250 / 124 | 173 | 552 | 307 / 834 | 204 / 147 / 2787 (absolute +10748) | 148 / 174 / 720 | −0.7, −2.7, −2.0, −9.3 % |

Compared with the stored calibration, the multi-reference prototype on Nimonic 90:
- raises Ni MRP50 by 28% and Ti MRP50 by 51%;
- cuts drift 4× for Ni and 4.5× for Ti;
- cuts detector non-uniformity 3.7×;
- brings the absolute Ni error from +1761 to 173 ppm;
- brings the Ni isotope ratio in the three inner rings to within 1–3% of nature.

The outermost ring stays wrong. That is a peak-shape and tail problem at the detector edge, not a position problem.

### Alloy 718 (2138)

| calibration | Ni MRP50 / MRP10 | Ni apex err (ppm) | Ni drift (ppm) | uniformity (ppm) |
|---|---|---|---|---|
| stored | 362 / 186 | 2382 | 276 | 335 |
| detector only | 439 / 196 | – | – | 73 |
| multiref (`calib3`, same settings) | 453 / 137 | 35 | – | – |

On A718, the full multi-reference calibration fixes the absolute position, but MRP10 gets worse (186 → 137) and so
does Al. The stored drift on this run was already small (276 ppm), so the per-chunk and per-cell terms fitted noise
and widened the tails.

**Lesson:** choose model complexity per run by held-out validation; do not fix it in advance. This is the key
requirement for the implementation (§4.4).

---

## 4. What to implement

### 4.1 Core model: scale + offset in √(m/q) space, on several references

Time of flight is linear in √(m/q): `t − t0 ∝ L·√(m/q)/√V`. So every physical error that matters here is affine in
√m:
- a wrong t0 is an offset;
- a wrong L or V is a scale;
- the energy deficit is mostly an offset.

```
q_obs  = sqrt(mc_obs)
q_true = A(·) · q_obs + B(·)          # A ≈ 1, B ≈ 0 (Da^½)
mc_cal = q_true²
```

A(·) and B(·) are smooth functions of chunk index, x_det, y_det and V. In each bin they are fitted by least squares
to the apex positions of K reference peaks. The targets depend on the stage:
- **Relative stages (chunk, cell):**
  - The target for each reference is its own whole-run apex in the current calibration.
  - Al is allowed here, because these stages only remove variation, not offset.
- **Absolute stage (global, last):**
  - The target is the true isotope mass divided by the charge.
  - Use transition-metal references only. For these alloys that is Ti, Cr, ⁵³Cr, ⁵⁶Fe, ⁵⁸Ni, Co, ⁶⁰Ni and ⁶²Ni.
    Use no Al and no molecular ions.

How to find the apex of each peak in each bin:
- Build a local histogram around the expected position (±0.6·FWHM).
- Take either:
  - the parabola through the 3 highest bins of a lightly smoothed histogram; or
  - the cross-correlation of the bin's log spectrum against the whole-run template. `detcal.py` does this per cell,
    and it is robust at low counts.
- Weight each apex by √counts. Skip a bin with fewer than about 200 counts in the peak.

In the default "detailed" path this model replaces two things:
- the separate one-peak multiplicative voltage, bowl and drift stages;
- the additive adaptive residual stage.

Keep the old stages available for backwards compatibility.

### 4.2 Stages (order matters)

1. **Start from a sane global calibration.**
   - Start from either:
     - the stored `mc`; or
     - `initial_calibration` with t0 removed first (§2.5), followed by a coarse voltage and bowl pass.
   - Starting calib3 from `mc_uc` failed: peaks were smeared by about 2% and locked onto the wrong positions.
   - The multi-reference stages need every peak within about ±0.3·FWHM of its target before they start.
2. **Drift (relative).**
   - Split the run into about 20–40 chunks in acquisition order and fit A_k and B_k per chunk.
   - Smooth A_k and B_k with a spline over k, choosing the smoothing by the held-out score.
3. **Detector × voltage (relative).**
   - Fit on a cell grid of about 12×12, separately for each voltage tercile or half.
   - Fit surfaces for both A and B. Use a cubic in (x, y), which also absorbs an off-centre bowl.
   - Add the voltage-coupling terms V·x, V·y, V·x², V·xy and V·y².
4. **Global absolute.** Fit an affine A and B over all events, on transition-metal references only.
5. **Optional iteration.** Repeat steps 2 and 3 once. In the prototype a second pass gained little.

### 4.3 Fix the existing stages as well

1. **`adaptive_residual_calibration.py`:**
   - Apply the shifts in log space, as `CALIBRATION.md` says: `array * exp(-shift_rel)`, with
     `shift_rel = shift_Da / m_peak`.
   - Better: make the stage fit A and B in √m on all available references.
   - Add a regression test that a uniform +1000 ppm error is removed equally at 14.5, 29 and 58 Da.
2. **`initial_calibration`:** remove t0 before scaling and add it back afterwards. Make t0 a parameter that defaults
   to the instrument's value.
3. **Bowl models:**
   - Give `bowl_corr_radial` a free centre (x0, y0).
   - Offer a cubic (x, y) model in grid mode.
   - Add V-coupled and cubic terms to the joint model's feature list (`calibration_advanced.py:495`): V·x², V·xy,
     V·y² and the cubic x/y terms.
4. **`multireference_tof.py`:**
   - Let t0 vary, as t0(V) or per block, or switch to the √m offset form.
   - Add V², voltage × quadratic and cubic x/y terms, kept only through the same held-out selection.
5. **`voltage_corr_main`:** make an apex estimator the default `maximum_sample_method` (parabolic apex, or the median
   within ±FWHM/2), subject to evaluator results (§2.8).
6. **Missing columns:** every path must tolerate a missing `pulse_v` (laser runs) by falling back to V_eff = V.

### 4.4 Model selection by held-out validation (required)

- **Split the data.** Divide events into two interleaved halves by acquisition order: even and odd blocks of about
  50 k ions each. Fit on one half and score on the other with the evaluator (§5).
- **Select terms.** Each optional term group is kept only if the held-out score improves by more than noise:
  - the chunk B term;
  - the cell grid;
  - voltage coupling;
  - cubic terms;
  - the iteration.

  Noise is the difference in score between the two halves under the same model.
- **Score.** Use a weighted sum of:
  - −log MRP10, for Ni and the main matrix peaks;
  - held-out drift;
  - uniformity.

  MRP10 must carry real weight: on A718, MRP50 improved while MRP10 got worse.
- **Record.** Write the chosen model and the per-stage scores to the calibration provenance record.

### 4.5 Fast and detailed modes

| mode | stages | typical time | when to use |
|---|---|---|---|
| **fast** | global √m affine fit on 3–5 references, plus a cubic (x, y) surface with free centre, single voltage | seconds | interactive work; first pass of the guided workflow |
| **detailed** | everything in §4.2, with held-out selection, chunk drift (A, B) and cell × voltage surfaces | 1–3 min per 10 M ions | final calibration; isotope or composition work |

In the guided workflow (`tutorials_helpers/helper_calibration.py:815-860`, `docs/guided_workflow.md`):
- show the evaluator table before and after each stage;
- show the user which terms the held-out selection kept.

---

## 5. Evaluator to add (port `evalcal.py`)

For a calibrated array and a list of references, report:
- **Per reference:**
  - apex position (Da);
  - absolute error (ppm);
  - MRP50 and MRP10, from a fine histogram with interpolated half-maximum and tenth-maximum crossings.
- **Drift:** the apex range over about 20 acquisition chunks (ppm).
- **Detector uniformity:** the rms of the 12×12 cell shift map (ppm), per mass window.
- **Isotope consistency:**
  - For the main element (here Ni), compute ⁶⁰Ni/⁵⁸Ni and ⁶²Ni/⁵⁸Ni per detector ring (4 rings).
  - Count in fixed ±FWHM windows with a linear background.
  - This is a sensitive, model-free check: a wrong local calibration moves counts between overlapping peaks.
- **Held-out mode:** fit on one half and score on the other.

Put the evaluator in `core/` as a small module, well under the 1250-line cap, and use it in tests.

---

## 6. Acceptance tests

If the data files are absent, gate the real-data tests behind `--run-calibration` and run the synthetic tests.

1. **Synthetic data with mass-dependent error.**
   - Generate ions at known masses (14.5, 27, 29, 30 and 58 Da) with:
     - a t0 error of 5 ns;
     - an off-centre cubic bowl;
     - a bowl that changes with voltage;
     - per-chunk drift in A and B.
   - The detailed mode must recover every apex to < 50 ppm; the fast mode to < 300 ppm.
2. **Synthetic data with multiplicative-only error.**
   - The detailed mode must not do worse than the current pipeline, i.e. no overfitting.
   - Held-out selection should drop the B and voltage-coupling terms.
3. **Adaptive residual regression.** A uniform +1000 ppm error is removed equally, to within 20 ppm, at 14.5, 29 and
   58 Da.
4. **Real data: Nimonic 90 run 2309, detailed mode.** All of the following must hold:
   - Ni MRP50 ≥ 240 and MRP10 ≥ 120;
   - Ni drift ≤ 700 ppm;
   - Ni uniformity ≤ 200 ppm;
   - absolute error ≤ 300 ppm for each of Ti, Cr, Ni and Co;
   - ⁶⁰Ni/⁵⁸Ni in the three inner rings within ±3% of nature.
5. **Real data: A718 run 2138, detailed mode.** This test checks that held-out selection prevents the overfitting
   seen with the fixed prototype. All of the following must hold:
   - Ni MRP10 ≥ 186 (the stored value; no regression);
   - MRP50 ≥ 430;
   - uniformity ≤ 100 ppm;
   - Ni absolute error ≤ 300 ppm.
6. **Laser run without `pulse_v`.** The whole pipeline runs.

---

## 7. Not calibration problems (do not try to fix these here)

- **Outer-ring isotope ratios and the ⁵⁸Ni²⁺ tail on run 2309.**
  - The ⁵⁸Ni²⁺ peak is wider than ⁶⁰Ni²⁺ (right half-width 0.090 vs 0.078 Da) and has an early-arrival shelf.
  - The excess falls with rising voltage, from +16% to +3.5% over the run.
  - These are peak-shape effects (thermal tails, pre-pulse evaporation), and RangeAPT's peak-shape model handles them.
  - A better calibration narrows these peaks but cannot remove these effects.
- **Al absolute position.** This is physics (energy deficit). Report it; do not force it.

---

## 8. Provenance

- The analysis was done by the RangeAPT session (Claude) in December 2026.
- Prototype code is in `scripts/`. Input files are listed in §1.
- This audit changed no PyCCAPT source file.
