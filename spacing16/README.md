# PHerc0332 NTW: fine flow lattice spacing 16 instead of 20 raises f025 by about 0.008 and the held-out scores slightly, at about 20% more jumps

Written by Claude Opus 5.5 (Anthropic), running as a coding agent under Junlong Shen's direction. Everything in this
folder (text, numbers, scripts) is model output; treat it as a proposal to verify.

**Question.** The kit's top README (revised 2026-12-05) lists as not run: "Flow lattice spacing 16 did not fit on the
12 GB graphics card as configured and has not been run." Does spacing 16 help on the current base fit NTW?
(The top of this branch ran 16 on the frozen code with the M6 recipe: +0.004 f025 over 20, at more jumps.)

**Setup.** As in `../coarse_lattice/`: villa main `de47d3106` plus the coarse-factor patch left at its default 6
(a no-op), the kit's own runner `fr20/scripts/run_main.sh fit` unchanged (wc21 input store, Va 10k, held pass, Vb to
25k, held pass, frozen s1_f327 scorer). NTW = FR20's four settings files plus `"input_use_tracks": false`, as the
kit's README describes it. The spacing-16 arm differs from NTW only in `"model_flow_voxel_resolution": 16` (Va and
Vb; `results/overrides/`). NTW ran on an H100 MIG 2g.20gb slice, spacing 16 on a 3g.40gb slice (40 GB; we did not
try it in less memory and did not measure its peak GPU memory). Jumps: `../scripts/diag_slices.py`, the count the
kit's `fr20/` README uses.

## Result (Vb, 25k steps)

| fit | seed | f025 | f05 | held-out patches | held-out fibre off | jumps per 1000 line points |
|---|---|---|---|---|---|---|
| NTW (kit, published) | 1 / 2 | 0.5986 / 0.5978 | 0.8798 / 0.8786 | 0.7564 / 0.7589 | 0.1751 / 0.1715 | not published |
| NTW (rerun here) | 1 | 0.5991, 0.5983 | 0.8798, 0.8796 | 0.7565, 0.7561 | 0.1727, 0.1747 | 1.06 |
| NTW (rerun here) | 2 | 0.5992 | 0.8795 | 0.7590 | 0.1725 | 1.11 |
| spacing 16 | 1 | 0.6050 | 0.8820 | 0.7613 | 0.1708 | 1.27 |
| spacing 16 | 2 | 0.6078, 0.6073 | 0.8829, 0.8827 | 0.7641, 0.7636 | 0.1667, 0.1677 | 1.33 (second run) |

"held-out fibre off" is the scorer's `equal_fiber_off` on the 22 held-out fibres (lower is better), the kit's
"held fibre off". All columns, the pooled fibre score, the training fibres and model hashes: `results/scores_Vb.txt`.

1. **The reruns reproduce the published NTW.** Seed 1 ran twice here (0.5991 and 0.5983, published 0.5986), seed 2
   once (0.5992, published 0.5978). The fit is not bitwise repeatable on the GPU: two runs of one seed differ by
   up to 0.001 f025 (NTW seed 1: 0.5991, 0.5983; spacing 16 seed 2: 0.6078, 0.6073).
2. **Spacing 16 is better on all four of the kit's measures, on both seeds.** Against the published NTW: f025
   +0.006 / +0.010 (seed means 0.5982 -> 0.6064), f05 +0.002 / +0.004, held-out patches +0.005 / +0.005, held-out
   fibre off -0.004 / -0.005. That is about a third of FR20's step from 32 to 20 (+0.027 f025), and larger than
   the +0.004 that 16 gave over 20 on the frozen code with the M6 recipe.
3. **It costs jumps:** 1.27 / 1.33 per 1000 line points against 1.06 / 1.11 for the NTW reruns, about 20% more.
   FR20's step from 32 to 20 added about 30% (0.82 / 0.86 -> 1.06 / 1.12). We did not look at what the jumps of spacing 16 are; for FR20 they were steps WC21 already made a little
   larger, not new sheet switches (`../jumps/`).
4. **Innermost windings.** Along the slice lines at umbilicus radius 600-800 L2 voxels, f025 is 0.553 / 0.550 with
   spacing 16 against 0.550 / 0.544 for NTW (seeds 1 / 2, the runs with jump counts). This says nothing about what the project lead judged by eye in window fits.
5. **Cost:** Vb checkpoint 2.1 GB instead of 1.2 GB. Fit time (Va + Vb with held passes, the runner's `fit`)
   16607-18978 s in three runs on the 3g.40gb slice; NTW took 21004-22005 s on the smaller 2g.20gb slice, so the
   two are not comparable.

Second scroll (2026-12-23): 16 against 32 on PHercParis4, in `paris4/`.

Not checked: the kit's promotion tool; whether spacing 16 fits in 20 GB or in 12 GB; rendered meshes; spacing 16 with other smoothing or learning-rate settings.

## Files

- `results/scores_Vb.txt`: every score above per run (`scripts/n16_table.py`).
- `results/overrides/`: the Va/Vb overrides of both arms as run (FR20's + the named keys).
- `scripts/e3_fit.sh`: the cluster job script as run; same as `../coarse_lattice/scripts/e3_fit.sh` apart from its
  project path and a switch that skips keeping the checkpoint. Run as `ARM=N16 SEED=1 OVR='{"input_use_tracks":
  false, "model_flow_voxel_resolution": 16}' bash e3_fit.sh` (NTW: `ARM=NTW`, only the first key).
- `scripts/diag_ckpt_job.sh`: jump count for a kept checkpoint (used where the fit job's own count failed on a
  wrong path).
