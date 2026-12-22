# CT profile across the fitted windings (written 2026-12-22 before any number was seen)

Question: do the winding surfaces of the patch-snapped PHerc0332 fit sit at a more consistent depth in the CT sheets than
those of the same fit without the snap, over the whole fit range and not only on the 51 traced lines (z 1653-4542)?

Measure. For windings 5-60 on a common (winding, z, angle) grid, spacing 8 L2 voxels, in 13 z slabs of 128 voxels
(CT chunk rows 6, 11, ..., 66 clipped to the fit range), raw CT (L2, 9.6 um) sampled at -12..+12 voxels along the surface
normal. Points whose profile leaves the slab or touches masked (0) CT are dropped. A = max - min of the mean profile over
|offset| <= 10 (about one winding spacing, 19.6 voxels). A does not depend on which layer of the sheet the surface follows.
Blocks = slab x 5 windings, both arms >= 500 points.

Arms (final checkpoints): N16 s1 (no snap, patch weight 8), S16A s1 (patch snap, weight 8), N16R32 s2 (no snap, weight 32).

Controls. shift: S16A moved a constant 3 voxels along the normal -> pooled A within 5% of S16A (else A depends on depth).
jitter: S16A moved by a smooth random field, sd 2 voxels -> A must fall clearly (else the measure has no sensitivity).
Pure-geometry check: forward(inverse(x)) within 0.1 voxel.

Rule. "The snap also improves sheet following away from the traced lines" only if S16A's pooled A > N16's AND A is higher
in >= 2/3 of the blocks, separately inside z 1653-4542 and outside it. N16R32 s2 against N16 s1 is the no-snap spread.
Anything else is reported as it comes out. One run; no change of windings, slabs or window after seeing numbers.

Pictures (by rule). The block with the median gain in A inside the traced range and the one outside: middle winding of the
block, 600 x 600 L2 voxels centred on the middle of the winding's longest unmasked run at the slab's mid z (base fit); CT L1 (4.8 um)
averaged over +-1 voxel along the normal, both arms side by side with the same grey window; and a 400 x 400 voxel XY crop
through the picture centre with every winding of both fits drawn on CT.

Rerun (written 2026-12-22 after run ct-profile-a, before the rerun). In run a the inverse check failed its 0.1-voxel line on
its worst sampled point (1.0085; the one-slab smoke pass had 0.0163). The rerun (ct-profile-b) records the error of every
point used and drops points above 0.1. Everything else is unchanged; the pictures are redrawn at run a's places with plain
titles and contours interpolated in z. If the pooled A or block counts change enough to break the rule, the result is
reported as failed; otherwise run b's numbers are the ones published, with run a's next to them.
