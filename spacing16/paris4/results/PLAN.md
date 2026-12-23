# Flow lattice spacing on a second scroll: PHercParis4 (written 2026-12-22 17:35Z, before the spacing-32 fits were submitted)

Question: on PHerc0332 a flow lattice of 32 voxels (the kit's M6 recipe) costs about 0.025 f025 against 20 or 16. Does the same
hold on PHercParis4, where villa's default is already 16?
Known when this was written: the spacing-16 fits' scores (runs/p4-fit-B-s1, -s2: f025 0.7684 / 0.7719, fibre points off
0.0927 / 0.0915, CT contrast 8.96 / 8.92). They are the comparison arm, not rerun.

Fit: everything as in PLAN.md arm B (z 14000-16000, villa defaults, stored patch positions, same held-out points), one override:
model_flow_voxel_resolution 32. The coarse lattice moves with it (factor 6), as in the PHerc0332 test. Seeds 1 and 2.
Measures: the three of PLAN.md with the same scripts (tools/p4/held_eval.py, tools/b/ct_profile.py --scroll p4).
Rule. "The finer lattice is confirmed on a second scroll" if spacing 16 beats 32 in held-out human-winding f025 for both seeds with a
mean gain >= 0.01, AND its fibre points off are not higher than at 32 by more than the seed spread. CT contrast is reported
but not part of the rule (it does not measure winding numbers). The 95% interval over collections (tools/p4/compare.py) is
reported with it: PLAN.md's test showed that 583 points resolve about +-0.027, so a pass whose interval includes 0 is
published as "same direction, not resolved".
Any outcome is published in the fork next to paris4/. No further settings are tried on this window before the January reopening.
Stop: fits not finished by 2026-12-23 17:00Z.
