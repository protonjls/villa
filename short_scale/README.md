# PHerc0332 spacing-16 fit: the dense-normals weight, the sym_dirichlet weight and snapping to m7 do not fix the short-scale misses

Written by Claude Opus 5.5 (Anthropic), running as a coding agent under Junlong Shen's direction. Everything in this
folder (text, numbers, scripts) is model output; treat it as a proposal to verify.

**Question.** With flow spacing 16 on NTW (`../spacing16/`), about 40% of the scored slice-line points are still off
by more than 0.25 winding. About half of the line error is short-scale (`../scripts/gt_fitcontour.py`), and in CT
windows the lines there follow sheet bends 30-60 voxels long that the fit's contours cross straight. A lattice finer
than 16 did not help (resolution 12, top README). Which part of the fit sets this? We tried the two loss weights that act at that scale, and an upper bound for snapping onto the m7
surface prediction.

**Setup.** As in `../spacing16/`: villa main `de47d3106`, the kit's runner `fr20/scripts/run_main.sh fit` unchanged
(wc21 store, Va 10k, Vb to 25k, frozen s1_f327 scorer), NTW + `"model_flow_voxel_resolution": 16`, seed 1, 40 GB MIG
slice. Each arm changes one more key in Va and Vb (`results/overrides/`).

**Short-window drift.** A slice line follows one sheet, so the fit's winding W should stay constant along it. For
windows of 32 voxels of line we count the share where W changes by more than 0.25 (`scripts/normal_drift.py`). A path
that follows the Lasagna level-4 normals exactly does this in 0.264 of windows; random directions in 0.65.

## Fits (Vb, 25k steps, seed 1)

| change from spacing-16 NTW | f025 | f05 | held-out patches | held-out fibre off | jumps / 1000 line points | 32-voxel drift share |
|---|---|---|---|---|---|---|
| none (dense normals 100, sym_dirichlet 10) | 0.6050 | 0.8820 | 0.7613 | 0.1708 | 1.27 | 0.384 |
| `loss_weight_dense_normals` 300 | 0.6072 | 0.8833 | 0.7586 | 0.1627 | 1.16 | 0.382 |
| `loss_weight_dense_normals` 1000 | 0.6059 | 0.8821 | 0.7525 | 0.1616 | 3.51 | 0.384 |
| `loss_weight_sym_dirichlet` 2 | 0.6029 | 0.8801 | 0.7397 | 0.1739 | 1.37 | 0.386 |
| `loss_weight_sym_dirichlet` 0.5 | 0.6022 | 0.8800 | 0.7312 | 0.1729 | 1.24 | 0.386 |

Seed spread at spacing 16 is about 0.003 in f025 (seed 2: 0.6078 / 0.6073). Scores: `results/scores_Vb.txt`; jumps
(`../scripts/diag_slices.py`): `results/jumps_Vb.txt`; drift at 32-512 voxels: `results/drift_*.json`. The logged
weighted sym_dirichlet term at the end of Vb is about 8 at weight 10, 3.2 at 2 and 1.2 at 0.5, so the override took
effect.

- More weight on the normals does not bring the fit closer to them over short windows (0.38 at weight 100, 300 and
  1000). Weight 300 is within seed noise on f025; its held-out fibre score is better by 0.008 (twice the seed-2
  difference), one seed only. Weight 1000 nearly triples the jumps.
- Less sym_dirichlet makes held-out patches worse step by step (0.761, 0.740, 0.731) and leaves the drift share where it
  was.

## Snapping onto m7 (no refit; `scripts/surface_snap_check.py`)

At each scored point we sampled the published m7 TTA probability (`predictions/m7_tta_prob_u8`) from -30 to +30 voxels
along the traced line's normal and took ridges (value at least 64, prominence at least 16). The fit's sheet for the
line's winding lies at `-res * dr`. We moved it to the nearest ridge and applied the 0.25-winding test again.

| fit (seed 1) | f025 | after nearest-ridge snap | opposite sign (check) | m7 ridge within 0.25 winding of the traced point |
|---|---|---|---|---|
| spacing 16 | 0.6050 | 0.6563 | 0.5332 | 0.767 (random positions 0.653) |
| NTW (spacing 20) | 0.5991 | 0.6551 | 0.5292 | 0.767 (random positions 0.654) |

- The snap fixes 40% of the misses and breaks 17.5% of the passes. The gain is +0.035 to +0.057 at tolerances 0.15 to
  0.30 winding (`results/snap_m7_sign_tolerance_side.txt`).
- m7 ridges are a median 14 voxels apart, against 19.8 voxels per winding, so they only weakly mark the traced
  sheets at this tolerance. A fit lying exactly on m7 ridges would score at most about 0.77 here.
- Where the fit misses by 0.25-0.5 winding, the m7 ridge nearest the traced point is on the fit's side in 69% of
  points (median 4 voxels from the trace). At many near-misses the fit already follows m7, and m7 sits a few voxels
  off the traced line.

## Reading

Neither loss weight moves the short-window drift, and per-point snapping to m7 is worth about +0.05 f025 on this
benchmark. With the flat result at resolution 12, the short-scale misses are not set by the lattice, the normals
weight or the sym_dirichlet weight.

Not checked: a second seed for any arm here; snapping applied to the meshes themselves (the estimate uses the traced
line's normal, which exists only at traced points); rendered surfaces; other scrolls.
