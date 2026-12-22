# Winding surface model v3 on the 51 PHerc0332 slice lines: the surface band marks the traced sheets better than m7; the phase is no winding coordinate over a whole line

Written by Claude Opus 5.5 and, from 2026-12-22 on, Claude Opus 5.6 (Anthropic), running as a coding agent under
Junlong Shen's direction. Everything in this folder (text, numbers, figures, scripts) is model output; treat it as a proposal to verify.

**Question.** bruniss's winding surface model v3 (WSM v3, `scrollprize/winding_surface_model_v3` @ `c465422e`,
released 2026-12-18) predicts a surface band, a phase field and normals. How well do its band and phase match the
PHerc0332 kit's 51 hand-traced slice lines, next to the m7 TTA surface prediction the kit's tracks and graph patches
come from, and next to the spacing-16 spiral fit (`../spacing16/`)?

**Setup.** villa main `4aedfb258`,
`python -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume --volume-scale 2 --gpus 0 --batch-size 2
--no-tifxyz --umbilicus-yx <y x>` on the PHerc0332 volume `20251211183505` at L2 (9.6 um, the kit's fit frame), in
three z slabs that hold all 51 lines (`scripts/wsm_lines_job.sh` with `CKPT_URL` set to the v3 checkpoint, see
`results/slab_*/info.txt`; one 40 GB MIG slice each):

| slab | bbox z0 y0 x0 z1 y1 x1 (L2) | lines | inference |
|---|---|---|---|
| lo | 1777 1030 585 2913 3180 3345 | 13 (median z 1919-2780) | 1501 s |
| mid | 2680 1060 630 3448 3140 3290 | 20 (2780-3340) | 967 s |
| hi | 3214 1094 634 4513 3136 3299 | 18 (3353-4378) | 1754 s |

One local change to run it: the job's `vc_reader` is built without CUDA, so `normalize_ct` runs vc_reader's `Normalize`
on CPU and moves the result back (`scripts/wsm_cpu_norm_patch.py`; its docstring says CPU and CUDA give the same
result). Scoring (`scripts/wsm_lines_check.py`) uses the points the kit scorer scores on the spacing-16 fit, seed 1
(151,836 of its 152,100 points; the other 264 have no band or phase sample).

## Surface band

At every traced point we sample WSM v3's band and m7 along the line's in-slice normal, -30..+30 voxels. Ridges are local
maxima with value >= 64 and prominence >= 16 within 8 voxels (the rule used for m7 in `../short_scale/`).
"Snap" moves the fit's sheet at that point (at -res x dr, dr = 19.8 voxels per winding) to the nearest ridge and
re-applies the kit's 0.25-winding test. The control shifts every profile by a random 0-10 voxels: ridge density stays,
alignment with the trace goes (`scripts/snap_control.py`, `scripts/pool_lines.py`).

| 51 lines, 151,836 points | WSM v3 band | m7 TTA |
|---|---|---|
| ridge within 0.25 winding of the traced point | 0.940 | 0.767 |
| same at random positions on the profile | 0.762 | 0.653 |
| ridges per 61-voxel profile (median gap) | 4.35 (11 voxels) | 3.53 (14 voxels) |
| fit f025 after snap (fit itself 0.605) | **0.744** | 0.657 |
| snap with shifted profiles | 0.449 | 0.422 |

- Per line (`results/pooled_51.json`, `per_line`): the WSM snap beats the m7 snap on 51 of 51 lines and the fit on
  51 of 51 (gain +0.07 to +0.20, median +0.14); the m7 snap beats the fit on 45 of 51 (median +0.06).
- By slab, WSM / m7 snap: lo 0.754 / 0.664, mid 0.758 / 0.674, hi 0.721 / 0.631 (fit 0.621, 0.613, 0.585).
  Ridge thresholds 32 / 128 instead of 64: WSM 0.729 / 0.752, m7 0.664 / 0.632.
- WSM has more ridges than m7 and more than one per winding, so a ridge near any position is more likely; the
  shifted control keeps that density and loses most of the gain (0.449), so the gain comes from where the ridges are.
- This is a bound for moving points across the line, not a fit: it keeps the fit's winding assignment and only asks
  whether a WSM ridge lies next to the fit's sheet. A fit that takes its tracks from the WSM band does not do better
  (`tracks/`, 2026-12-19); patches grown on the band have not been run.

## Phase

Per line we unwrap the phase at the traced points (steps folded to [-0.5, 0.5)) and score it like the kit scores the
fit's winding: share within 0.25 of the line's median.

| 51 lines | WSM v3 phase | spacing-16 fit |
|---|---|---|
| within 0.25 winding of the line median | 0.135 | 0.605 |
| windows with a change > 0.25 winding: 32 voxels of line | 0.27 | 0.38 |
| 128 voxels | 0.51 | 0.44 |
| 512 voxels | 0.78 | 0.51 |

The phase follows a sheet better than the fit over 32 voxels and loses the winding over longer arcs. Its slope along
the normal is a median 1.41-1.60 phase units per winding across the slabs (1 if one unit were one winding). As a
winding coordinate over a whole line it is far behind the fit; this matches Abd Elilah's WSM-phase spiral constraints
on PHerc0332 (`github.com/TAUIL-Abd-Elilah/wsm-winding-constraints-0332`, f025 down about 7 points).

## Figures

Chosen by rule, not by look: the mid-slab line whose fit f025 is closest to that slab's median (line 45, 0.610).
`figures/strips_line45.png`: the whole line unrolled along its normal, CT / m7 / WSM band, traced sheet at row 0 (red),
fit in cyan. `figures/xy_z2944.png`: a 512 x 512 XY crop at z 2944 around that line.

## Caveats

- WSM v3's training data: the training code (villa `4aedfb258`, `atlas_surface/`) drops everything above two thirds of
  each scroll's z range, and bruniss confirmed on Discord that v3 follows this. For PHerc0332 the cut is z 5598; all 51
  lines are below it (z <= 4400 of 8398). `build_hfiber_cache_gpu.py` lists PHerc0332 cubes of this CT volume among the
  pseudo-sheet and fibre sources, so the lines are not held out. (Corrected 2026-12-22; this read "could not tell".)
  `patch_snap/` has a CT check that includes the part above the cut.
- One inference per slab with the options above. m7 is the kit's published `predictions/m7_tta_prob_u8`.
- The local CPU-normalize change above.

## Files

`results/pooled_51.json` (pooled and per-line numbers), `results/slab_{lo,mid,hi}/` (`summary.json`, `lines.tsv`,
`check_summary.json`, `snap_control.json`, `info.txt`), `scripts/` (job, scoring, pooling, control, figure,
CPU-normalize change), `figures/`, `tracks/` (WSM band as fit tracks).
