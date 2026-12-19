# WSM v3 ridges as patch positions (PHerc0332, kit test window)

The fit's main same-winding supervision is the kit's patches: 50,988 grown with Will Stevens' pipeline9 on the m7
surface prediction, plus the band-seed patches. Here every patch vertex is moved along its patch normal onto the
nearest ridge of the WSM v3 surface band before the fit starts. On the kit's test window this raises slice f025 by
about 0.03 on both seeds; the kit README puts seed noise in this window at about 0.008.

## Setup

- Fit: as in `../tracks/`: villa `a833ac554` spiral-fitting with the kit runner, the kit's base fit NTW at flow
  spacing 16 (`../../spacing16/`), no track inputs, window z 1600-4700 (all 51 slice lines lie inside). Seeds 1 and 2,
  one 40 GB MIG slice per fit, about 3.3 h each.
- Snap (`scripts/patch_snap.py`): the WSM v3 band over the window at L2 (the inference of `../`), copied into a dense
  array. For each valid vertex with a finite grid normal, the band is sampled at the nearest voxel from -5 to +5
  voxels along the normal; the vertex's shift is the nearest local maximum >= 64 (parabolic sub-voxel peak). The
  shifts are smoothed over the patch grid (Gaussian, sigma 4 voxels, tapering to 0 where few neighbours found a
  ridge) and capped at 5 voxels. Vertices without a ridge nearby and patches outside the band window stay where they
  are.
- The snap is a run-only line in the job's copy of `spiral-fitting/object_store_inputs.py` (`materialize_patches`,
  see `scripts/wt_fit_snap.sh`), cached per patch UUID so every stage loads the same positions. The object store, its
  links and all other inputs are unchanged.
- What it moved (`results/patch_snap_lines.txt`): the loader materializes 182,380 patches (254 M vertices); 240 M
  vertices have a normal, 114 M of them found a ridge. Mean move 0.74 voxels: 70% of the vertices move less than 1
  voxel, 6% move 3-5 voxels.
- Control: every vertex moved a constant 3 voxels along its own patch's normal (seed 1). The normal's sign follows each
  patch's grid orientation, so whether a patch moves inward or outward varies from patch to patch.
- Scored with `../tracks/scripts/diag_slices.py` (the kit scorer's line loader and transform, so f025 is the kit's
  slice f025). Held-out patches and fibres are not scored in a window fit.

## Result

| arm | f025 seed 1 / 2 | mean | f05 seed 1 / 2 | jumps per 1000 points | radial distance per winding (voxels) |
|---|---|---|---|---|---|
| no snap (`../tracks/`) | 0.5942 / 0.5957 | 0.5950 | 0.8740 / 0.8751 | 1.30 / 1.25 | 19.94 / 19.94 |
| WSM snap | 0.6250 / 0.6244 | 0.6247 | 0.8819 / 0.8804 | 1.33 / 1.33 | 19.59 / 19.61 |
| 3-voxel shift (control) | 0.5280 / - | - | 0.8300 / - | 1.81 / - | 20.03 / - |

- The snapped fits are better on 49 and 50 of the 51 lines (against no-snap seed 1); the two no-snap seeds against
  each other split 30 / 21.
- Every umbilicus-radius bin gains, from 0.559 against 0.545 at radius 600-800 to 0.702-0.704 against 0.660-0.666 at
  1200-1400, and so does every z bin (`results/diag_*.txt`).
- The 3-voxel shift costs 0.066, so the fit follows patch positions at this scale.

The gain is not an offset toward the traced lines. The traced lines sit about 1-2 L2 voxels off the CT sheet peaks
(branch `pherc0332-slice-line-offset` of this fork); moving them onto the peaks (to first order: each residual shifted
by the point's offset over the radial distance per winding) raises the no-snap fits to 0.604 / 0.606. Against those corrected lines the snapped fits score 0.637 / 0.636. With each fit's own best radial
translation removed (constant plus x and y, fitted to the residuals), the scores are 0.609 / 0.610 without the snap
and 0.643 / 0.641 with it. The per-point difference between snapped and unsnapped fits has a translation of 0.2 voxels
and a median size of 1.25 voxels (`results/attrib.txt`, `scripts/snap_attrib.py`).

## Figures (seed 1)

- `figures/lines.png`: f025 of each of the 51 lines without and with the snap.
- `figures/strips.png`: three lines picked by rule (f025 gain closest to the 25th, 50th and 75th percentile of the
  per-line gains), the middle 300 points of each, unrolled along the line's in-slice normal, over CT and the WSM band.
  Red dashed = traced sheet, cyan = fit without the snap, yellow = with it. Fit position to first order: offset =
  -residual x radial distance per winding.
- `figures/xy_z3560.png`: 192 x 192 voxel XY crop at the middle line's median z, centred on it by rule; red circles =
  traced points within 1 voxel of the slice.

Made by `scripts/fig_snap.py` from the two fits' scored points.

## Limits

- Window fits and two seeds. Whole-scroll fits are running; they also give the kit's held-out patch and fibre
  measures.
- One setting: search radius 5 voxels, band threshold 64, smoothing sigma 4 voxels.
- WSM v3 was not held out from PHerc0332 (see `../`).
- The runner refreshes the point and fibre links from the stored patch positions before the patches are loaded. Points
  attach by grid position, so they move with their vertex.

## Files

`results/diag_{snap,shift}-s*.txt` (summaries; `Vb` is the final stage; the no-snap ones are in `../tracks/results/`),
`results/lines_Vb_*.tsv` (per-line f025 and jumps), `results/patch_snap_lines.txt` (snap statistics: the 182,380-patch
line is the fit stage, the 799-patch line the held pass), `results/attrib.txt` (offset check),
`results/overrides_Vb_snap_s1.json` (full config; seed 2 differs only in the seed).
`scripts/`: `wt_fit_snap.sh` (job: band copy, loader change, kit runner, scoring), `band_dense.py` (dense band
window), `patch_snap.py` (the snap), `patch_snap_test.py` (known-answer test: a plane 2.7 voxels from a ridge lands
within 0.3 voxels; holes kept; taper at the ridge's edge; cache; constant shift), `snap_attrib.py`. The published
`patch_snap.py` adds one branch that the window fits did not have: in the runner's held pass, patches not seen in the
fit (the held-back evaluation patches) keep their stored positions. It changes no number here (the window fits score
no held-out patches). Site paths are placeholders.
