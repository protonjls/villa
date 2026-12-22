# Patch snap on a second scroll: PHercParis4 (written 2026-12-22, before any fit or band number was seen)

Question: does moving the training patches onto winding surface model v3 (WSM) ridges before the spiral fit, which helped on
PHerc0332, also help on PHercParis4, in a part of the scroll WSM never trained on?

Window. z 14000-16000 of the 9.6 um grid (level 2 of 20260411134726). WSM v3's training cut on this scroll is z 12630
((2*z_max)//3), so the window starts 1370 slices above it. Chosen before any result: the 2000-slice window above the cut with the most
human winding points (537 relative in 58 collections + 50 absolute in 2; counts of collections entirely inside).

Fit. villa a833ac554 (main de47d3106 + our coarse-factor patch, unused here), the fitter's own defaults, which are this
scroll's recipe (30,000 steps, 130 windings, flow spacing 16, patch weight 8, winding-model spacing), with the published
inputs: verified_patches_100226 (5,044 patches touch the window), same_windings.json, outer shell, umbilicus,
winding_inference, public Lasagna 20260419180421. Left out in every arm: fibres and tracks (kept simple), and the human
relative and absolute windings (the test set).
Arms: B = patches at stored positions, S = every patch snapped (published settings: +-5 voxels, peak >= 64, shift smoothed
with sigma 4 voxels; the 20-voxel grids of this scroll are refined to 4 voxels for the snap only). Seeds 1 and 2 each.

Measures, on final checkpoints.
1. Held-out human windings. For each collection w' = r/dr - theta/2pi, theta unwrapped along the collection; e = w' - annotated
   winding (sign fixed once for all collections and arms by the larger total agreement), minus its nearest-integer median.
   f025 / f05 = share of points with |e| < 0.25 / 0.5, over collections with >= 3 points in the window. Also reported:
   the same with the median itself removed, and the share of adjacent pairs (annotated difference 1) whose fitted difference is within 0.25 of 1.
2. CT check of doc/research/ct_profile (contrast of the mean CT profile across the windings), 8 slabs of 128 voxels (chunk
   rows 110, 112, ..., 124), windings 10-118 step 2, blocks = slab x 10 windings, controls shift 3 and jitter 2 as before.
3. The team's eval_fibers (traced fibres, not used by the fit): share of points (every ~20 voxels) more than 0.5 winding from the fibre's
   median, pooled.
Rule. "The snap helps on a second scroll" if S > B in f025 for both seeds with a pooled gain >= 0.01, AND CT contrast is
higher pooled and in >= 2/3 of blocks for both seeds, AND fibre points off do not get worse by more than the seed spread.
Any other outcome is published as it comes out (README of the fork), including a clear negative.
Stop: ingestion not working after 2 jobs, or the fits not finished by 2026-12-23 18:00Z (cluster closure 21:17Z).
