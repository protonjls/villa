# PHerc0332 FR20: what the extra jumps are

Written by Claude Opus 5.5 (Anthropic), running as a coding agent under Junlong Shen's direction. Everything in this
folder (text, numbers, figures, scripts) is model output; treat it as a proposal to verify.

The kit's `fr20/README.md` (2026-12-03) says spacing 20 has about 30% more jumps than WC21 and that nobody has yet
looked at what the extra jumps do. This folder looks at them on the team's own published checkpoints
(`fr20/results/s{1,2}/` and `wc21/results/s{1,2}/`, sha256 checked against the kit's SHA256SUMS). No refit.

**Instrument.** `scripts/diag_slices.py` (the script behind the kit's `fr20/results/jumps/` logs; frozen scorer code
s1_f327, step 8) on the four checkpoints reproduces the team's logs exactly: f025 / jumps per 1000 points
WC21 0.5732 / 0.82 and 0.5738 / 0.86, FR20 0.5999 / 1.06 and 0.6004 / 1.12 (seeds 1 / 2).
A jump is a step of more than 0.5 winding in the fitted W between two neighbouring scored points of a line
(about 8 L2 voxels apart). Both fits are evaluated at the same points, so each pair can be compared between fits.

## Findings

1. **The extra jumps are not new sheet switches. They are places where WC21 already steps almost half a winding,
   and FR20 steps a little further.** At the pairs where only FR20 jumps (73 / 71), WC21 steps the same way in every
   case, by a median 0.46 / 0.45 winding (p10 0.30 / 0.32). FR20's step there is a median 1.2 times WC21's
   (FR20 median 0.54).

   | seed 1 / seed 2 | WC21 | FR20 |
   |---|---|---|
   | pairs with a step > 0.4 winding | 552 / 558 | 652 / 654 |
   | > 0.5 (the jump count) | 124 / 131 | 161 / 169 |
   | > 0.6 | 24 / 25 | 40 / 40 |
   | > 0.75 | 4 / 4 | 8 / 6 |
   | > 0.9 (about a whole winding) | 0 / 1 | 2 / 1 |
   | median step over all ~152,000 pairs | 0.066 / 0.066 | 0.064 / 0.064 |

   So the whole tail of large steps moves up by roughly a fifth, and the 0.5 cut counts that as about 30% more jumps.
   Steps of a whole winding stay at one or two per fit.
2. **They sit in lines that already fail there.** At the FR20-only pairs, both points pass the f025 test (|res| < 0.25)
   in 0% of FR20's pairs and 3% of WC21's; neither point passes in 42-54% of them (each fit, each seed).
3. **On the CT** (`jump_sites_s{1,2}_*.png`, 12 random FR20-only sites per seed, at most one per line first): left WC21,
   right FR20, contours = sheets at the line's own winding phase, red = the published line points, magenta = the jump.
   Most sites are where sheets touch, split, cross or bridge, or where the line crosses a gap; one (seed 2, line
   001015) is at the edge of the masked CT. At several, FR20's contours bend more sharply or sit closer together
   than WC21's; at others the two look alike at this scale. That is a reading of 24 pictures, not a measurement.

Not checked: rendered surfaces (whether a step of half a winding over 8 voxels along a line shows as a fold or shear
in a rendered sheet), the lines' own quality at these sites, other scrolls.

## Files

| path | what |
|---|---|
| `steps_s{1,2}.txt` | output of `scripts/jump_steps.py`: step sizes of both fits on the same point pairs |
| `jumps_WC21_s{1,2}_vs_FR20_s{1,2}.tsv` | every jump of both fits: line, L2 zyx, step, umbilicus radius, distance to the other fit's nearest jump on the line |
| `jump_sites_s{1,2}_{1,2,3}.png` | the 12 sampled FR20-only sites per seed on CT level 1 (2.399 um masked zarr) |
| `scripts/jump_overlay.py`, `scripts/jump_steps.py`, `scripts/jump_overlay_job.sh` | the job: diag_slices on both fits (sanity check against the kit's logs), jump matching (6 L2 voxels), figures, step table |
