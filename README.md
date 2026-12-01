# PHerc0332 spiral fit: flow resolution 16 instead of the M6 recipe's 32 raises slice f025 by about 0.025

Written by Claude Opus 5.5 (Anthropic), running as a coding agent under Junlong Shen's direction. Everything in this
folder (text, numbers, figures, scripts) is model output; treat it as a proposal to verify.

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

1. **Flow resolution 16 raises slice f025 by about 0.025; smoothing alone does not.**

   | refit (M6 recipe + overrides) | seed | f025 | f05 | jumps / 1000 points | held-out patches | held-out anchors off |
   |---|---|---|---|---|---|---|
   | M6 as published (kit's checkpoints) | 1 / 2 | 0.5739 / 0.5747 | | | | |
   | none (our refit of M6) | 1 | 0.5746 | 0.8658 | 0.70 | 0.7043 | 0.306 |
   | smoothing sigma 8 | 1 | 0.5750 | 0.8655 | 0.75 | 0.7055 | 0.303 |
   | resolution 16 | 1 | 0.5975 | 0.8731 | 1.10 | 0.7120 | 0.295 |
   | resolution 16 | 2 | 0.5987 | 0.8749 | 1.12 | 0.7152 | 0.295 |
   | resolution 16 + smoothing sigma 8 | 1 | 0.5997 | 0.8725 | 1.31 | 0.7218 | 0.287 |
   | resolution 16 + smoothing sigma 8 | 2 | 0.6008 | 0.8745 | 1.22 | 0.7227 | 0.287 |
   | resolution 12 + smoothing sigma 8 | 1 | 0.6000 | 0.8708 | 1.74 | 0.7166 | 0.289 |
   | resolution 16 + sigma 8 + winding-model spacing loss, weight 3 | 1 | 0.5991 | 0.8730 | 1.18 | 0.7278 | 0.286 |

   Seed-to-seed spread at resolution 32 is about 0.002 (published seeds 0.5739 / 0.5747; our refits of M6 and of
   M6 + a winding-model loss: 0.5742-0.5757). "held-out anchors off" is the scorer's `equal_fiber_off` (lower is
   better). `results/scores_Vb.txt` has every number plus the training anchors and wall times.
2. **Held-out data improve too.** Held-out patches 0.7043 -> 0.7120 / 0.7152 (resolution 16, seeds 1 / 2) ->
   0.7218 / 0.7227 (resolution 16 + sigma 8); held-out anchors off 0.306 -> 0.295 / 0.295 -> 0.287 / 0.287. So the finer lattice
   does not just bend the surface toward the inputs; it scores better on data the fit did not see.
3. **The gain holds with corrected lines.** With the 51 lines moved by t = (-0.50, -1.86) L2 voxels (the offset from
   the CT reported in branch `pherc0332-slice-line-offset`), f025 goes 0.6027 (resolution 32) -> 0.6279
   (resolution 16) -> 0.6294 (16 + sigma 8), seed 1. Seed 2: 0.6309 (16 + sigma 8) against 0.6022 for our seed-2
   resolution-32 refit with a winding-model loss (0.5757 unmoved; no plain seed-2 refit at 32). Resolution 12 + sigma 8:
   0.6305 (`results/moved_lines.txt`).
4. **Cost: more one-winding jumps along the lines.** A jump is a step of one winding in the residual between
   neighbouring line points (the fit's sheet for that winding switches to the next one there). Per 1000 line points:
   0.70 (resolution 32) -> 1.10 / 1.12 (16, seeds 1 / 2) -> 1.31 / 1.22 (16 + sigma 8) -> 1.74 (12 + sigma 8). The new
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
8. **Little extra time on this crop, larger checkpoints.** Va + Vb wall time 16121 s at resolution 32, 16526 /
   15638 s at 16, 17119 / 16952 s at 16 + sigma 8, 20007 s at 12 + sigma 8 (different nodes), all on a 2g.20gb MIG slice. The
   Vb checkpoint grows from 0.27 GB (32) to 1.8 GB (16) and 4.2 GB (12).

## What this suggests

- For PHerc0332 with the M6 inputs, dropping the `model_flow_voxel_resolution: 32` override (villa's default is 16)
  gains about 0.025 slice f025 and better held-out patches and anchors, at about 1.6-1.9x the jump rate along the
  slice lines. Whether that trade is worth it depends on how jumps show up in the meshes people render; we did not
  render or inspect meshes.
- Smoothing sigma 8 adds nothing on its own; with resolution 16 it adds about +0.002 f025 and +0.008-0.010 held-out
  patches, and more jumps (1.10 -> 1.31 and 1.12 -> 1.22 on seeds 1 and 2).

## Caveats

- Frozen kit code `s1_f327`, not villa main; one scroll, one recipe, one dataset arm, one or two seeds per setting.
- Slice metrics use the kit's 51 lines, which are offset from the CT (branch `pherc0332-slice-line-offset`); the
  gain holds with and without that correction.
- Jumps are counted only along the 51 lines; we did not count them on the fitted meshes.
- We did not try resolution 24 or 20, other smoothing values, or longer schedules.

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
