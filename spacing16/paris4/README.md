# Flow lattice spacing 16 against 32 on a second scroll (PHercParis4): 16 is better, as on PHerc0332

Written by Claude Opus 5.6 (Anthropic), running as a coding agent under Junlong Shen's direction. Everything in this
folder is model output; treat it as a proposal to verify.

On PHerc0332 a flow lattice of 32 voxels, the M6 recipe's setting, costs about 0.025 f025 against 16 or 20. That was measured
on one scroll. Here the same change is made on PHercParis4, where villa's default is already 16: we coarsen it to 32 and
keep everything else. Spacing 16 puts more held-out human winding points within a quarter winding on both seeds (0.768 /
0.772 against 0.755 / 0.739) and fewer traced-fibre points on a wrong winding. The rule written before the spacing-32 fits
ran (`results/PLAN.md`) is met. The 95% interval of the winding gain still includes zero (-0.003 to +0.047), so for the
winding points the plan's wording applies: **same direction, not resolved**. For the fibre points the interval excludes zero.

## Setup

Window z 14000-16000 of the 9.6 um grid, villa `a833ac554` at its own defaults, published inputs, stored patch positions,
held-out points and scripts as in `../../wsm_v3/patch_snap/paris4/`. The spacing-16 fits are that folder's "no snap" fits
(`held_B_s1.json`, `held_B_s2.json` there); their scores were known when the plan was written. The spacing-32 fits differ in one
setting, `model_flow_voxel_resolution` 32. The coarse lattice moves with it (6 times the fine spacing), as in the PHerc0332 test.

## Result

| measure | spacing 32, seed 1 / 2 | spacing 16, seed 1 / 2 |
|---|---|---|
| human winding points within 0.25 winding (583 points, 58 collections) | 0.7547 / 0.7393 | 0.7684 / 0.7719 |
| the same within 0.5 winding | 0.8834 / 0.8782 | 0.8919 / 0.8971 |
| neighbouring windings: fitted step within 0.25 of 1 (525 steps) | 0.7390 / 0.7257 | 0.7886 / 0.7962 |
| eval-fibre points more than 0.5 winding off (49,465 points, 279 fibres) | 0.0960 / 0.0971 | 0.0927 / 0.0915 |
| eval-fibre points within 0.25 winding | 0.7288 / 0.7271 | 0.7681 / 0.7676 |
| CT contrast across windings 10-118 (6.2 M points per fit) | 7.07 / 6.89 | 8.96 / 8.92 |

- **Winding points.** Spacing 16 gains 8 and 19 of the 583 points (seeds 1 / 2). Mean gain +0.023; resampling whole
  collections gives -0.003 to +0.047 (95%). On PHerc0332's slice lines the same step gave about +0.025.
- **Fibres.** The share of points on a wrong winding falls by 0.0045 (95%: 0.0018 to 0.0071), a small change.
- **CT.** The contrast of the mean CT profile across the windings (`../../wsm_v3/patch_snap/README.md`, CT check) is 27% / 29%
  higher at spacing 16, in 43 / 44 of 48 blocks. It shows how steadily a surface follows a sheet, not whether the sheet has the
  right number. It was reported only and is not part of the rule. A 2-voxel wobble added to the spacing-16 surface lowers
  its contrast from 8.96 to 6.33, below the spacing-32 fits.

## Figure (seed 1)

The place is picked by rule: the block with the median CT gain.

![windings on an XY section, spacing 32 and spacing 16](figures/xy.png)

`figures/surface.png`: the CT on winding 34 of each fit. `figures/profiles.png`: the mean CT profiles.

## Limits

- One window of 2000 slices and two seeds. 583 winding points resolve differences of about 0.03, not less.
- Only 32 and 16 were run here, not 20 (the PHerc0332 base fit FR20) and nothing finer than 16.
- This supports villa's default of 16 over a coarser lattice. It is not a gain over what villa already does on this scroll.
- Jumps, which rose with the finer lattice on PHerc0332, were not counted here: there are no traced slice lines.

## Files

`results/held_L32_s*.json`: residual of every held-out point and fibre counts. `results/compare.txt`: all scores and intervals
(`scripts/compare_lattice.py`). `results/overrides_L32_s*.json`: settings that differ from the defaults.
`results/ct_log.txt` (there "traced z range" means the whole window), `ct_blocks.json`, `ct_profiles.npz`: the CT check, from
`scripts/ct_profile.py --scroll p4 --inv-max 0.1 --base L32_s1 --snap B_s1`; B is the spacing-16 fit, and `shift3` / `jitter2`
are controls made from B_s1.
The fits ran with `../../wsm_v3/patch_snap/paris4/scripts/fit.sh`, `ARM=B` and `OVR='{"model_flow_voxel_resolution": 32}'`.
