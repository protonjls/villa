# PHerc0332 spiral fit: a finer flow lattice than the M6 recipe's 32 raises slice f025 by up to about 0.025, at more one-winding jumps

Written by Claude Opus 5.5 and, from 2026-12-22 on, Claude Opus 5.6 (Anthropic), running as a coding agent under
Junlong Shen's direction. Everything in this folder (text, numbers, figures, scripts) is model output; treat it as a proposal to verify.

**Follow-up, 2026-12-04:** the kit team made spacing 20 their base fit FR20 on villa main. On that benchmark the gain
comes from the fine flow lattice, not from the coarse lattice that moves with it (coarse factor 4 or 10 instead of 6:
f025 within 0.002): see `coarse_lattice/`.

**Jumps, 2026-12-04:** the about 30% more jumps of FR20 are not new sheet switches: where only FR20 jumps, WC21
already steps the same way by a median 0.45-0.46 winding, and FR20 steps about 1.2 times that. Steps of a whole winding
stay at one or two per fit. See `jumps/`.

**Spacing 16 on NTW, 2026-12-16:** on the kit's base fit NTW (FR20 without track inputs), spacing 16 instead of 20
gives f025 0.6050 / 0.6078 against the published 0.5986 / 0.5978 (seeds 1 / 2) and better held-out patches and
fibres on both seeds, at about 20% more jumps (1.27 / 1.33 against 1.06 / 1.11). It ran on a 40 GB MIG slice. See
`spacing16/`.

**What does not fix the remaining misses, 2026-12-18:** on spacing-16 NTW (seed 1), the dense-normals weight (300,
1000) and the sym_dirichlet weight (2, 0.5) leave f025 within 0.003 and the short-window drift along the lines at
0.38; lower sym_dirichlet makes held-out patches worse. Snapping each point to the nearest m7 ridge would raise f025
by about 0.05 at most. See `short_scale/`.

**Winding surface model v3, 2026-12-18:** on all 51 slice lines a ridge of WSM v3's surface band lies within 0.25
winding of 94% of the traced points (m7 77%). Moving each spacing-16 fit point to the nearest WSM ridge would raise
f025 from 0.605 to 0.744 (m7 ridges 0.657), and WSM beats m7 there on every line. Its phase is no winding coordinate
over a whole line (0.135 against the fit's 0.605). See `wsm_v3/`. Fed to the fit as tracks (kit test window, two
seeds), the WSM band leaves f025 where it is: 0.594 against 0.595 without tracks (`wsm_v3/tracks/`, 2026-12-19).

**WSM v3 ridges as patch positions, 2026-12-19:** moving each kit patch vertex onto the nearest WSM v3 band ridge
before the fit (at most 5 voxels along the patch normal, 0.74 on average) raises slice f025 on the kit test window from
0.5942 / 0.5957 to 0.6250 / 0.6244 (seeds 1 / 2), better on 49 / 50 of the 51 lines, at about the same jumps (1.33 /
1.33 against 1.30 / 1.25). It is not an offset toward the traced lines: the gain holds against lines moved onto the CT
sheet peaks. On the whole scroll (2026-12-20) it raises f025 from 0.6050 / 0.6078 to 0.6399 / 0.6405, but held-back
patches drop from 0.7613 / 0.7641 to 0.7317 / 0.7340. With the held-back patches moved onto the ridges the same way,
the snapped fit is within 0.004 of the unsnapped one (seed 1, 2026-12-21). See `wsm_v3/patch_snap/`.

**Patch weight and a CT check, 2026-12-22:** with the patches on the ridges, patch radius weight 32 instead of 8 raises
f025 to 0.6468 / 0.6468; without the snap it adds only 0.002 / 0.001. It puts about 25% more training-fibre points on
the wrong winding (1033 / 1046 against 825 / 835 of 20,930). A check that needs no traced lines, the mean CT profile
across windings 5-60 over the whole fit range, has 42% more contrast with the snap (seed 1), also in the third of the
scroll WSM v3 was not trained on. See `wsm_v3/patch_snap/`.

**Patch snap on a second scroll, 2026-12-22:** on PHercParis4 (z 14000-16000, above WSM v3's training cut) the snap again
makes the fit follow the sheets better (CT contrast 8.96 / 8.92 to 11.31 / 11.92), but agreement with held-out human winding
annotations does not improve (0.768 / 0.772 without the snap, 0.753 / 0.755 with it). See `wsm_v3/patch_snap/paris4/`.

**Spacing 32 against 16 on a second scroll, 2026-12-23:** on PHercParis4 (z 14000-16000, villa defaults, where 16 is already
the default) coarsening the lattice to 32 lowers agreement with 583 held-out human winding points from 0.768 / 0.772 to 0.755 /
0.739 (seeds 1 / 2; mean difference 16 minus 32: 95% interval -0.003 to +0.047), and the fibre and CT measures are worse too. See
`spacing16/paris4/`.

**Setup.** The PHerc0332 spiral evaluation kit, `https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/`,
`repro/`: the frozen fit code `s1_f327248db2c1f694` (villa branch `pherc0332-repro-s1_f327`), the M6 recipe
(`repro/recipes/M6/s{1,2}/{Va,Vb}/overrides.json`) and its dataset arm `dataset_tta_hub1030h_trim_aircrop_m1106`.
Every refit below is Va (10k steps from scratch) then Vb (resumed, to 25k), on one H100 MIG 2g.20gb slice, and
differs from the M6 recipe only in the overrides named in its row, set the same in Va and Vb.
Scored with the kit's frozen scorer on the Vb checkpoint: the 51 slice lines as published (step 8), the 597 held-out
patches and the 22 held-out anchor fibres. Every M6 invocation in `repro/launch/invocations/` and both M6 recipes set
`model_flow_voxel_resolution` 32; villa's `spiral-fitting/config.py` default is 16. `optimizer_flow_grad_smoothing_sigma_voxels`
is 16 in the M6 Vb recipe and unset in Va (code default 32).

## Findings

1. **A finer flow lattice raises slice f025, by about 0.025 at resolution 16; smoothing alone does not.** Seed 1, f025
   0.5746 (32) -> 0.5880 (24) -> 0.5945 (20) -> 0.5975 (16): most of the gain comes by resolution 20 (seed 2: 0.5933 at
   20, 0.5987 at 16).

   | refit (M6 recipe + overrides) | seed | f025 | f05 | jumps / 1000 points | held-out patches | held-out anchors off |
   |---|---|---|---|---|---|---|
   | M6 as published (kit's checkpoints) | 1 / 2 | 0.5739 / 0.5747 | | | | |
   | none (our refit of M6) | 1 | 0.5746 | 0.8658 | 0.70 | 0.7043 | 0.306 |
   | smoothing sigma 8 | 1 | 0.5750 | 0.8655 | 0.75 | 0.7055 | 0.303 |
   | resolution 24 | 1 | 0.5880 | 0.8719 | 0.80 | 0.7125 | 0.296 |
   | resolution 20 | 1 | 0.5945 | 0.8739 | 0.90 | 0.7140 | 0.292 |
   | resolution 20 | 2 | 0.5933 | 0.8734 | 0.90 | 0.7127 | 0.293 |
   | resolution 16 | 1 | 0.5975 | 0.8731 | 1.10 | 0.7120 | 0.295 |
   | resolution 16 | 2 | 0.5987 | 0.8749 | 1.12 | 0.7152 | 0.295 |
   | resolution 16 + smoothing sigma 8 | 1 | 0.5997 | 0.8725 | 1.31 | 0.7218 | 0.287 |
   | resolution 16 + smoothing sigma 8 | 2 | 0.6008 | 0.8745 | 1.22 | 0.7227 | 0.287 |
   | resolution 12 + smoothing sigma 8 | 1 | 0.6000 | 0.8708 | 1.74 | 0.7166 | 0.289 |
   | resolution 16 + sigma 8 + winding-model spacing loss, weight 3 | 1 | 0.5991 | 0.8730 | 1.18 | 0.7278 | 0.286 |

   Seed-to-seed spread at resolution 32 is about 0.002 (published seeds 0.5739 / 0.5747; our refits of M6 and of
   M6 + a winding-model loss: 0.5742-0.5757). "held-out anchors off" is the scorer's `equal_fiber_off` (lower is
   better). `results/scores_Vb.txt` has every number plus the training anchors and wall times.
2. **Held-out data improve too.** Held-out patches 0.7043 (resolution 32) -> 0.7125 (24) -> 0.7140 / 0.7127 (20, seeds 1 / 2) -> 0.7120 / 0.7152 (16) ->
   0.7218 / 0.7227 (resolution 16 + sigma 8); held-out anchors off 0.306 -> 0.296 -> 0.292 / 0.293 -> 0.295 / 0.295 -> 0.287 / 0.287. So the finer lattice
   does not just bend the surface toward the inputs; it scores better on data the fit did not see.
3. **The gain holds with corrected lines.** With the 51 lines moved by t = (-0.50, -1.86) L2 voxels (the offset from
   the CT reported in branch `pherc0332-slice-line-offset`), f025 goes 0.6027 (resolution 32) -> 0.6169 (24) ->
   0.6238 (20) -> 0.6279 (16) -> 0.6294 (16 + sigma 8), seed 1. Seed 2: 0.6220 (20), 0.6309 (16 + sigma 8) against 0.6022 for our seed-2
   resolution-32 refit with a winding-model loss (0.5757 unmoved; no plain seed-2 refit at 32). Resolution 12 + sigma 8:
   0.6305 (`results/moved_lines.txt`).
4. **Cost: more one-winding jumps along the lines.** A jump is a step of one winding in the residual between
   neighbouring line points (the fit's sheet for that winding switches to the next one there). Per 1000 line points:
   0.70 (resolution 32) -> 0.80 (24) -> 0.90 / 0.90 (20, seeds 1 / 2) -> 1.10 / 1.12 (16) -> 1.31 / 1.22 (16 + sigma 8) -> 1.74
   (12 + sigma 8). The new
   jumps are all one winding, spread over z and radius, and sit where the resolution-32 fit already has its
   clusters (right side and bottom of the ring), not in new regions (`figures/jumps_xy.png`,
   `results/jumps_compare_*.txt`). 73-87 of the resolution-32 fit's 107 jumps recur within 2 points in each of the
   five other fits compared there, so the finer fits keep most of the old jumps and add new ones.
5. **Resolution 12 is past the useful range.** With sigma 8, 16 -> 12 leaves f025 flat (0.5997 -> 0.6000) while
   jumps rise 1.31 -> 1.74 and held-out patches fall 0.7218 -> 0.7166.
6. **A winding-model spacing loss does not clearly remove the extra jumps.** The loss (`dense_spacing_mode`
   `winding_model`, weight 3; ray store from villa main b0306b882 `infer_winding_volume --spiral-supervision-only`
   with the `scrollprize/winding_model_9um` model, rays seeded on the published M6 seed-1 fit; `seed_rays.py`,
   `wind_infer_job.sh`, `merge_wind_stores.py`) on top of 16 + sigma 8 gives f025 0.5991, jumps 1.18 and held-out
   patches 0.7278 (seed 1), against 1.31 jumps on seed 1 and 1.22 on seed 2 without it: one seed, a drop about the
   size of the seed-to-seed difference.
7. **The gain is a net of moves both ways.** Seed 1, moved lines, step 2 (608149 points): 9.0 % fail the 0.25-winding
   test at resolution 32 and pass at 16 + sigma 8; 6.4 % go the other way (`results/pair_counts.txt`).
   `figures/pair_a_fail_b_pass.png` / `pair_b_fail_a_pass.png` show 4 windows each, picked at random among those
   points, on level-1 CT: the line (magenta) and the sheets of its winding family from both fits (yellow 32, cyan
   16 + sigma 8). Most of these points sit near the 0.25 threshold, so the two fits differ by a few voxels there.
8. **Little extra time on this crop, larger checkpoints.** Va + Vb wall time 16121 s at resolution 32, 14988 s at 24,
   15354 / 16551 s at 20, 16526 / 15638 s at 16, 17119 / 16952 s at 16 + sigma 8, 20007 s at 12 + sigma 8 (different nodes), all
   on a 2g.20gb MIG slice. The Vb checkpoint grows from 0.27 GB (32) to 0.57 GB (24), 0.95 GB (20), 1.8 GB (16) and
   4.2 GB (12).

## What this suggests

- For PHerc0332 with the M6 inputs, `model_flow_voxel_resolution` trades slice f025 against one-winding jumps along
  the slice lines, and held-out patches and anchors improve over 32 at every finer setting tried. Dropping the
  `model_flow_voxel_resolution: 32` override (villa's default is 16) gains about 0.025 f025 at about 1.6x the jump
  rate. Resolution 20 gets about 85 % of that gain (+0.020) at 1.3x the jump rate (0.90 against 0.70) and held-out
  scores within 0.003 of 16 on both seeds (seed 2: 0.5933, +0.019 over the published seed-2 M6 fit's 0.5747, at the
  same 0.90 jumps); 24 gets about 60 % (+0.013) at 1.14x (seed 1 only).
- Whether the extra jumps matter depends on how they show up in the meshes people render; we did not render or
  inspect meshes.
- Smoothing sigma 8 adds nothing on its own; with resolution 16 it adds about +0.002 f025 and +0.008-0.010 held-out
  patches, and more jumps (1.10 -> 1.31 and 1.12 -> 1.22 on seeds 1 and 2).

## Caveats

- Frozen kit code `s1_f327`, not villa main; one scroll, one recipe, one dataset arm, one or two seeds per setting.
- Slice metrics use the kit's 51 lines, which are offset from the CT (branch `pherc0332-slice-line-offset`); the
  gain holds with and without that correction.
- Jumps are counted only along the 51 lines; we did not count them on the fitted meshes.
- Resolution 24 has one seed. We did not try other smoothing values or longer schedules.

## Reproduce

`scripts/` holds the scripts as run (each file's header gives its command line): `refit_job.sh` +
`refit_e1_job.sh` (stage the arm, patch the overrides, run the kit's `run_reference` Va + Vb, score),
`e2_table.py` (`results/scores_Vb.txt`), `diag_slices.py` + `jumps_compare.py` (jumps), `gt_fitcontour.py` (moved
lines, long/short-scale split), `fitcontour_pair.py` (pair counts and figures). The overrides of each arm are in
`results/overrides/` (our refit of M6 used the recipe unchanged). `refit_job.sh` expects a local copy of the kit
(`DATA`) holding the arm's loose files as one tar (`plan_arm.py` + `stage_arm.sh` fetch and pack them;
`regen_store.py` rebuilds the one packed track store the server refused) and assembles the arm with
`assemble_arm_pyzstd.py`, a variant of the kit's `repro/assemble_arm.py`; `env_job.sh` sets up the frozen env
(site paths are left as required variables).
