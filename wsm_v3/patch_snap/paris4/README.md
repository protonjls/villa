# Patch snap on a second scroll (PHercParis4): the fit follows the sheets better, the winding numbers do not improve

The snap of `../` (every patch vertex moved onto the nearest WSM v3 ridge before the fit), tried on PHercParis4 in a part of
the scroll above WSM v3's training cut. The mean CT profile across the windings is 26% / 34% sharper with the snap (seeds
1 / 2). Agreement with human winding annotations that the fit never saw goes from 0.768 / 0.772 to 0.753 / 0.755. The
plan and its rule were written before any score was read (`results/PLAN.md`). The rule asked for a gain in both, with
fibres no worse, so **by our own rule the snap is not confirmed on this scroll**.

## Setup

- Window: z 14000-16000 of the 9.6 um grid (level 2 of volume `20260411134726`). The training code of WSM v3 drops everything
  above two thirds of a scroll's z range, here z 12630. We took the 2000-slice window above that cut with the most human
  winding points.
- Fit: villa `a833ac554` spiral-fitting at its own defaults (30,000 steps, 130 windings, flow spacing 16, patch weight 8,
  winding-model spacing), with the published inputs of `spiral_datasets/PHercParis4`: verified patches, same-winding points,
  outer shell, umbilicus, winding inference and the public Lasagna normals `20260419180421`. Fibres and tracks are off in
  every fit. One 40 GB MIG slice per fit, 42-62 min each.
- Snap: the settings of `../` (within 5 voxels, ridge >= 64, shifts smoothed with sigma 4 voxels). These patches store one
  vertex per 20 voxels instead of 4, so each grid is refined to 4 voxels for the snap and the stored vertices are kept
  (`scripts/snap_all.py`). Mean move 1.21 voxels, 9% of the vertices unmoved.
- Held out: the dataset's human relative and absolute windings and its `eval_fibers`. They are not in the fit's object store.

## Result

| measure | no snap, seed 1 / 2 | WSM snap, seed 1 / 2 |
|---|---|---|
| human winding points within 0.25 winding (583 points, 58 collections) | 0.7684 / 0.7719 | 0.7530 / 0.7547 |
| the same within 0.5 winding | 0.8919 / 0.8971 | 0.8851 / 0.8937 |
| neighbouring windings: fitted step within 0.25 of 1 (525 steps) | 0.7886 / 0.7962 | 0.7371 / 0.7790 |
| eval-fibre points more than 0.5 winding off (49,465 points, 279 fibres) | 0.0927 / 0.0915 | 0.0914 / 0.0919 |
| eval-fibre points within 0.25 winding | 0.7681 / 0.7676 | 0.7802 / 0.7785 |
| CT contrast across windings 10-118 (6.2 M points per fit) | 8.96 / 8.92 | 11.31 / 11.92 |

- **Winding annotations.** The snap loses 9 and 10 of the 583 points. Resampling whole collections puts the mean difference of
  the two seeds, -0.016, between -0.043 and +0.011 (95%, `results/compare.txt`). So the loss itself could be chance, but a gain
  as large as PHerc0332's (+0.034 f025 on its slice lines) is ruled out here.
- **Fibres.** The share of points on a wrong winding does not change.
- **CT.** The contrast (`../README.md`, CT check) is higher with the snap in 48 of 48 blocks for both seeds; the two unsnapped
  fits differ by 0.04. It shows how steadily the surface follows a sheet, not whether the sheet has the right number, and the
  band comes from this same CT. A 2-voxel wobble added to the snapped surface lowers it to 7.39.
- **The band is in the right place.** It is >= 64 within 2 voxels of 98% of the human relative-winding points, against 45-89%
  for the same points moved 4 or 8 voxels inward or outward (`results/snap.txt`).

On this scroll the snap improves where a surface lies within its sheet and leaves the winding assignment as it was. We have
not tested why PHerc0332 gained on its traced lines and this scroll did not. Two differences: the patches here are
the team's verified ones rather than patches grown automatically on m7, and the fit without the snap already starts higher
(0.77 against 0.61, on different test points).

## Figures (seed 1)

The place is picked by rule: the block with the median CT gain.

![windings on an XY section, without and with the snap](figures/xy.png)

`figures/surface.png`: the CT on winding 24 without and with the snap. `figures/profiles.png`: the mean CT profiles.

## Limits

- One window of 2000 slices, two seeds, one snap setting. 583 winding points are too few to resolve differences under about
  0.03.
- 546 of the 645 `eval_fibers` files do not name their coordinate space. We read them as full-resolution coordinates like the
  tagged ones; the group without any hint scores no worse in the unsnapped fits (7% of points off against 10%).
- The patch loader kept 4,877 patches with the snap and 4,876 without.
- The intervals in `results/compare.txt` were computed after the scores were known; the plan had only the rule.

## Files

`results/held_*.json`: residual of every held-out point and fibre counts (B = no snap, S = snap). `held_summary.txt`,
`ct_log.txt` (there "traced z range" means the whole window), `ct_blocks.json`, `ct_profiles.npz`: scores as printed.
`overrides_*.json`: fit settings that differ from the defaults. `scripts/`: `prep.sh` (download, object store), `band_snap.sh`
(WSM v3 band, snap), `fit.sh` (fit, held-out scores), `ct_profile.py --scroll p4`, `compare.py`. Site paths are placeholders.
