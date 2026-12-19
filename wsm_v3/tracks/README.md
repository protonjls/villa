# WSM v3 band as spiral-fit tracks (PHerc0332, kit test window)

The WSM v3 band marks the traced sheets better than m7 (`../README.md`). Does that reach the spiral fit when the fit
takes its tracks from the WSM band? On this setup, no.

## Setup

- Fit: villa `a833ac554` spiral-fitting with the kit runner, the kit's base fit NTW at flow spacing 16
  (`../../spacing16/`), restricted to the kit's test window z 1600-4700 (`z_begin`, `z_end`; all 51 slice lines lie
  inside). Seeds 1 and 2, one 40 GB MIG slice per fit, about 4.3 h each.
- Three arms, with the same config apart from the track keys:
  - no tracks: `input_use_tracks` false (NTW as published);
  - m7 tracks: `input_use_tracks` true, the kit's own tracks (579,258 inside the window);
  - WSM tracks: `input_use_tracks` true, only tracks extracted from the WSM v3 band, selected with
    `object_store_track_uuids`.
- WSM tracks: WSM v3 band over the window at L2 (villa `4aedfb258` `infer_volume`, same options as `../`), binarized
  at band >= 128 (20% of the nonzero band voxels), then `extract_surface_tracks.py` (villa `de47d3106`) with the slab
  geometry the kit's m7 tracks were extracted with (`z_chunk_depth_h` 2, `z_chunk_stride_h` 8, `yx_stride_v` 16,
  downsample 2; these are module constants, so the job edits them). 1,199,584 tracks, 64.4 M points, ingested into a
  copy of the kit's object store in the m7 tracks' frame with 0 problems, all inside the window.
- Track loss settings are the kit's (`loss_weight_track_radius` 20, track DT from step 2000).
- Scored with `scripts/diag_slices.py`, which uses the kit scorer's line loader and transform, so its f025 is the
  kit's slice f025. Held-out patches are not scored: 289 of the 597 evaluation patches lie outside the window.
  Window fits score about 0.01 below the whole-scroll spacing-16 fit on the same lines (0.605), so compare only within
  this table.

## Result

| arm | f025 seed 1 / 2 | mean | jumps per 1000 points | radial distance per winding (voxels) |
|---|---|---|---|---|
| no tracks | 0.5942 / 0.5957 | 0.5950 | 1.30 / 1.25 | 19.94 / 19.94 |
| m7 tracks | 0.5957 / 0.5954 | 0.5956 | 1.23 / 1.21 | 19.71 / 19.73 |
| WSM tracks | 0.5941 / 0.5937 | 0.5939 | 1.39 / 1.41 | 19.37 / 19.32 |

- The fit does use the WSM tracks: its radial distance per winding drops 3% and f025 at umbilicus radius 1200-1400 is
  0.643 / 0.644 against 0.660 / 0.666 without tracks. f025 does not rise, and jumps go up about 10%.
- The kit's m7 tracks change nothing either, which matches the kit README (track inputs off in the base fit).
- So the band's advantage at the traced points does not reach the fit through tracks at the kit's track settings.
  Tested: one band threshold (128), one slab geometry, default track loss. Not tried: patches grown on the WSM band in
  place of the m7-grown patches (the fit's main same-winding supervision).
  Moving the existing patches onto the WSM ridges instead does reach the fit: `../patch_snap/` (2026-12-19).

## Files

`results/diag_{none,m7c,m7b,wsm3}-s{1,2}.txt` (per-arm summaries; `Vb` is the final stage), `results/tracks_summary.txt`
and `binarize.json` (extraction), `results/ingest_wsm_s1.json` (ingest check), `results/overrides_Vb_wsm_s1.json`
(the WSM arm's full config; the other arms differ only in `input_use_tracks` and `object_store_track_uuids`).
`scripts/`: `wsm_band_job.sh` (band inference), `wsm_binarize.py`, `wsm_tracks_job.sh` (extraction; also keeps a MIG
device in `CUDA_VISIBLE_DEVICES`, which the extractor's GPU worker would replace), `wsm_ingest_uuids.py` (ingest and
UUID list), `wt_fit_wsm.sh` (fit; a run-only change lets the overrides name the 1.2 M UUIDs as `@<file>`, too long for
the environment variable the runner passes overrides in), `diag_slices.py`. Site paths are placeholders.
