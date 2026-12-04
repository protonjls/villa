# PHerc0332 FR20: the gain comes from the fine flow lattice; the coarse lattice spacing does not matter

Written by Claude Opus 5.5 (Anthropic), running as a coding agent under Junlong Shen's direction. Everything in this
folder (text, numbers, scripts) is model output; treat it as a proposal to verify.

**Question.** The kit's `fr20/README.md` (2026-12-03) notes that FR20 (flow lattice spacing 20 instead of WC21's 32)
also moves the coarse flow lattice, because villa's `spiral-fitting/transforms.py` builds every flow field with its
default `spatial_scale_factor` 6 (coarse lattice = fine // 6), so the two could not be set apart without a code change.
Which of the two carries the +0.027 f025?

**Setup.** villa main `de47d3106` plus a 5-file patch (`scripts/coarse-factor-a833ac554.patch`; also branch
`spiral-flow-low-res-scale-factor` on this fork) that adds one config key, `model_flow_field_low_res_scale_factor`
(default 6 = old behaviour), passed as `spatial_scale_factor`. The kit's own runner `fr20/scripts/run_main.sh fit`,
unchanged: wc21 input store, FR20 overrides, Va 10k, held pass, Vb to 25k, held pass, frozen s1_f327 scorer (given the
same one-line pass-through, a no-op at 6). Each arm's overrides differ from FR20's only in the keys named below
(`results/overrides/`). One H100 MIG 2g.20gb slice per seed, about 7.2 h per seed for the whole chain.
WC21 and FR20 seed 2 are the kit team's published fits; FR20 seed 1 was rerun here as a host check.

## Result (Vb, 25k steps)

| arm | fine / coarse spacing (vx) | f025 s1 / s2 | held-out patches s1 / s2 | held-out anchors pooled off s1 / s2 | jumps per 1000 line points s1 / s2 |
|---|---|---|---|---|---|
| WC21 (published) | 32 / ~192 | 0.5732 / 0.5738 | 0.7268 / 0.7274 | 0.1516 / 0.1516 | 0.82 / 0.86 |
| F32K4: resolution 32, factor 4 | 32 / ~128 | 0.5739 / 0.5754 | 0.7254 / 0.7220 | 0.1485 / 0.1474 | 0.85 / 0.83 |
| FR20 (published) | 20 / ~120 | 0.5999 / 0.6004 | 0.7494 / 0.7535 | 0.1414 / 0.1386 | 1.06 / 1.12 |
| FR20 (rerun here, s1) | 20 / ~120 | 0.5997 | 0.7511 | 0.1405 | 1.10 |
| F20K10: resolution 20, factor 10 | 20 / ~200 | 0.5974 / 0.5985 | 0.7543 / 0.7514 | 0.1417 / 0.1380 | 1.07 / 1.07 |

All columns, model hashes and the training anchors: `results/scores_Vb.txt`.

1. **The rerun reproduces the published FR20 seed 1**: f025 0.5997 vs 0.5999, held-out patches 0.7511 vs 0.7494,
   held-out anchors off 495 vs 498 of 3522. Re-scoring the published FR20 s1 checkpoint here differs in one line
   point (f025 0.5998738 -> 0.5998803). So the published WC21/FR20 numbers can stand in for the arms not rerun.
2. **Fine lattice 32 -> 20 at the default factor**: f025 +0.027 (seed means 0.5735 -> 0.6001), held-out patches +0.024.
3. **Coarse lattice at a fixed fine spacing**: ~192 -> ~128 at fine 32 moves f025 by +0.001 and held-out patches by
   -0.003; ~120 -> ~200 at fine 20 moves f025 by -0.002 and held-out patches by +0.001. Both are about the size of the
   seed spread, point opposite ways on the two metrics, and are an order of magnitude below the fine-lattice effect.
4. **Jumps follow the fine spacing** (0.82-0.86 at 32, 1.06-1.12 at 20) and barely move with the coarse one.

So FR20's gain is the fine lattice. Setting the coarse spacing apart (factor 4 or 10 instead of 6) bought nothing on
this benchmark, so the patch is not proposed to villa; it stays here for anyone who wants to check other scrolls.

Not checked: factors outside 4-10, fine spacing 16 on this benchmark (more GPU memory than 12 GB), other scrolls,
rendered meshes.

## Files

- `results/scores_Vb.txt`: every score above, per seed.
- `results/overrides/`: the Va/Vb overrides of the two new arms (FR20's plus the named keys).
- `scripts/coarse-factor-a833ac554.patch`: the villa patch (config key, transforms.py pass-through, descriptions,
  README, tests).
- `scripts/e3_setup.sh`, `scripts/e3_fit.sh`: the cluster job scripts (Apptainer, villa's builder image; paths are
  this cluster's). `e3_fit.sh` writes the arm's overrides, patches the frozen scorer's transforms.py the same way,
  and runs `run_main.sh fit`, then counts jumps with `../scripts/diag_slices.py`.
