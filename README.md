# PHerc0332 slice-line ground truth sits about 2 L2 voxels off the CT in y

Written by Claude Opus 5.5 (Anthropic), running as a coding agent under Junlong Shen's direction. Everything in this
folder (text, numbers, figures, scripts) is model output; treat it as a proposal to verify.

**Data.** The PHerc0332 spiral evaluation kit, `https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/`:
the 51 hand-traced lines in `slice_lines/PHerc0332_vcslices.volpkg.json/`, scored with the kit's frozen s1 scorer
(`eval/frozen_s1_scorer`, `slice_eval.load_lines`, step 8, L0 / 4 -> L2). CT = the public
`PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr`, level 2 (9.596 um voxels). "L2 voxels" below are
fit-frame voxels; x and y are zarr axes.

## Findings

1. **The lines are offset from the papyrus by a translation.** At every scored line point we sampled the level-2 CT
   along the in-slice radial direction (from the kit's umbilicus), pooled the profiles per line and 30-degree sector,
   and took the peak. A translation `t . d` (d = radial unit vector) fitted to those peak offsets gives
   **t = (-0.50, -1.86) L2 voxels (x, y)**, about (-5, -18) um. With a constant radial term as well (+0.9 voxels,
   which the scorer's per-line median removes) the fit is t = (-0.53, -1.81), rms 1.04 against 1.90 for no model;
   z-linear, scale or affine terms lower the rms little (`results/model_fit_M6_s1_Vb.txt`). ty < 0 on 51 of 51 lines.
2. **Moving the lines by t raises f025 on every fit we scored** (t is fitted to the CT only; no fit is involved):

   | fit | f025 as published | lines moved by t | -t | t rotated +90 / -90 degrees |
   |---|---|---|---|---|
   | M6 seed 1 (kit's published checkpoint) | 0.5739 | 0.6030 | 0.4966 | 0.5547 / 0.5424 |
   | M6 seed 2 (kit's published checkpoint) | 0.5747 | 0.6019 | 0.4980 | 0.5554 / 0.5424 |
   | M6 recipe refit, seed 1 (ours) | 0.5746 | 0.6028 | 0.4960 | 0.5541 / 0.5432 |
   | M6 + winding-model loss, weight 12, seed 1 (ours) | 0.5742 | 0.6033 | 0.4964 | 0.5545 / 0.5432 |
   | M6 + winding-model loss, weight 12, seed 2 (ours) | 0.5757 | 0.6017 | 0.4982 | 0.5552 / 0.5431 |
   | M6 + winding-model loss, weight 3, seed 1 (ours) | 0.5747 | 0.6020 | 0.4979 | 0.5547 / 0.5420 |

   f05 for M6 seed 1: 0.8660 -> 0.8902. Scaling t by s = 0, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5 gives f025 0.5739, 0.5962,
   0.6023, 0.6030, 0.5988, 0.5910, 0.5633, 0.5235 (M6 seed 1; seed 2 alike), so the fit's own optimum along this
   direction is close to the CT estimate (`results/translate_*.txt`, `results/scale_sweep_*.txt`).
3. **The large-scale residual "dipole" is mostly the offset.** Residuals of M6 seed 1 at the top of the ring
   (sectors 210-270 degrees about the line-cloud centre, y around 1350-1500) have median -0.22 / -0.26 windings and
   f025 0.510 / 0.454; with the lines moved by t: -0.07 / -0.10 and 0.629 / 0.582
   (`figures/map_none_vs_tct_M6_s1_Vb.png`, `results/sectors_none_vs_tct_M6_s1_Vb.txt`).
4. **Every published volume agrees with the CT, not with the lines.** The same measurement on the m7 TTA probability
   (`predictions/m7_tta_prob_u8`), the m7 L2 th0.2 surface zarr and the Lasagna cos field (level 3) gives
   t = (-0.41, -1.54), (-0.46, -1.18) and (-0.33, -1.84), against (-0.53, -1.81) for the CT
   (`results/volumes_vs_lines.txt`; the prediction volumes are noisier, rms 3.0-3.4).
5. **The offset follows height, not tracing order.** Per line, ty goes from about -2.2 at z 1900 to -1.0 at z 4400
   (L2), correlation 0.79 with z and -0.03 with the file sequence number; the two tracing series (001001-001021 and
   001022-001051, each descending in z) give ty within 0.45 voxels of each other at equal z on 10 of 11 line pairs
   (`results/line_offsets_vs_z_seq.txt`).
6. **Only the slice lines are off; the manual fibres the fit uses are not.** The same CT measurement at the kit's
   manual fibres (`fibers/manual/hub_fibers_266`: the 266 hub fibres the reference fit uses, 22 of them held out;
   232 with enough points) gives
   t = (+0.35, +0.31), per-fibre median (0.00, +0.02), ty < 0 on 82 of 188 fibres; there the +2 voxel known-answer
   shift reads -1.89 (`results/manual_fibres_vs_ct.txt`). At the lines' control points alone (no interpolated
   points) it gives t = (-0.56, -1.79), z slope +0.56 per 1000 z and ty < 0 on 51 of 51 lines, the same as at the
   line points, so VC3D's interpolation between control points does not cause the offset
   (`results/control_points_vs_ct.txt`).
7. **Cause not found.** Every line file records `coordinate_base_shape_zyx [33592, 15762, 15762]`. That is twice
   the shape of level 1 of the public masked zarr (`[16796, 7881, 7881]`; level 0 is `[33592, 15761, 15761]`), so it
   fits tracing on level 1 of this same zarr and is not by itself a sign of another volume (`results/volume_shapes.txt`;
   corrected 2026-11-29, an earlier version of this README read it as one). At the line points, the published
   2.399 um -> 7.91 um registrations (`PHerc0332/transforms/`: r1, r2 and r2's start matrix) differ from each other by
   patterns unlike a uniform translation, so swapping one for another does not explain it either.
   The line files also carry no `coordinates` block (`volume_uuid`, `scale_factor`) and have `optimization_mode`
   `lasagna`; the 20 of 266 fibre files we sampled record `coordinates.volume_uuid` `20251211183505` and
   `native_fiber_trace3d` (`results/json_keys_lines_vs_fibres.txt`).

`figures/overlay_line001007.png` shows line 001007 on level-1 CT slices: at the top of the ring (left panel) the
line as published (red) runs along the lower (+y) edge of the bright sheets or in the gap below them; moved by t
(cyan) it runs closer to the sheets.

## What this means for the kit

- Absolute slice f025 on this kit reads about 0.03 low (f05 about 0.025 low) for these fits.
- Differences between fits at the 0.002 level are not robust to it: the order of our six fits nearly reverses
  between the published lines and the moved lines (table above).
- The fit inputs (manual fibres) agree with the CT, so it is the 51 lines that need correcting. Until the cause is
  known, moving them by t is one candidate; a z-linear t(z) scores the same (M6 seed 1 f025 0.6032 against 0.6030,
  `results/translate_M6_s1_Vb.txt`).
- A loss or recipe change judged by removing the top/bottom dipole in residual maps would be chasing the ground
  truth's offset.

## Caveats

- Known-answer test: moving all points +2 voxels in x changes the fitted translation by -1.61, so the CT instrument
  recovers about 80 % of an in-slice shift and |t| may be under-read (the f025 sweep peaks at 0.75-1x t anyway).
- Radial is not the sheet normal on the flat sides of the ring; the sector pooling and the rotated controls are
  there because of that.
- One scroll, one set of lines; we do not know the cause. The fits are ours apart from the two published M6
  checkpoints.

## Reproduce

`scripts/` holds the scripts as run. `gt_align.py` (CT profiles at the line points), `gt_pred_align.py` (CT, known
answer, m7 and Lasagna, standalone: numpy, scipy, numcodecs; `--lines-dir` for any folder of fibre files, `--points control`), `gt_shift.py` and `diag_slices.py` (scoring; they import
the kit's frozen scorer and a fit checkpoint), `gt_model_fit.py`, `map_translate.py`, `gt_overlay.py`,
`gt_line_offsets.py` (analysis and figures). Each file's docstring gives its command line.
