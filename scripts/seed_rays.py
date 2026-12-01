#!/usr/bin/env python3
"""Seed rays for winding-model inference from a FROZEN-tree spiral checkpoint, using the frozen tree's own
infer_winding_volume.build_seed_rays (raw-spiral seeds; the frozen spiral-fitting modules build the model).
Run in the frozen env with SPIRAL_SCRIPTS_DIR=<frozen spiral-fitting>.
    python seed_rays.py CKPT UMBILICUS OUT.npz --z-range Z0 Z1 [--winding-range A B] --winding-step 3 --seed-spacing 60"""
import argparse, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('fit_checkpoint'); ap.add_argument('umbilicus'); ap.add_argument('out')
ap.add_argument('--z-range', type=int, nargs=2, default=None); ap.add_argument('--winding-range', type=int, nargs=2, default=None)
ap.add_argument('--winding-step', type=int, default=3); ap.add_argument('--seed-spacing', type=float, default=60.0)
ap.add_argument('--device', default='cuda:0')
a = ap.parse_args()
import importlib.util, os
# the frozen env does not install vesuvius: load the frozen tree's module file directly (its top level imports only
# the standard library and numpy; build_seed_rays imports the spiral-fitting modules from SPIRAL_SCRIPTS_DIR)
_path = os.environ.get('IWV_PATH', '/opt/w/src/vesuvius/src/vesuvius/neural_tracing/winding_models/infer_winding_volume.py')
_spec = importlib.util.spec_from_file_location('iwv_frozen', _path)
iwv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(iwv)
# frozen build_seed_rays does cfg.setdefault(f"model_{key}", cfg[key]) for old-style keys and so raises KeyError on a
# checkpoint whose cfg holds only the current model_* names (published M6: KeyError 'num_flow_integration_steps').
# Fill each missing old-style key from its model_* alias (the frozen flatten_spiral_checkpoint._checkpoint_config does
# the reverse mapping); values are unchanged.
_orig_load = iwv._load_checkpoint_cfg
def _load_with_aliases(path):
    ck = _orig_load(path); cfg = dict(ck['cfg']); filled = []
    for k in list(cfg):
        if k.startswith('model_') and k[6:] not in cfg:
            cfg[k[6:]] = cfg[k]; filled.append(k[6:])
    # keys build_seed_rays reads eagerly but the M6 cfg lacks under both names (num_flow_timesteps: nothing in the
    # frozen spiral-fitting tree reads model_num_flow_timesteps except tests/test_flow_stage_slabs.py) -> None, which
    # setdefault then copies to model_<key>; the frozen model builder works without them (diag_slices, gt_shift)
    absent = [k for k in ('num_flow_integration_steps', 'flow_integration_solver', 'num_flow_timesteps', 'num_flow_stages',
                          'flow_bounds_z_margin', 'flow_bounds_radius', 'flow_voxel_resolution', 'flow_field_type',
                          'gap_expander_logit_resolution', 'gap_expander_num_windings', 'gap_expander_lr_scale',
                          'linear_z_resolution', 'initial_dr_per_winding') if k not in cfg]
    for k in absent:
        cfg[k] = None
    ck['cfg'] = cfg
    print(f'cfg aliases filled from model_*: {len(filled)} ({", ".join(sorted(filled))}); set to None: {absent}', flush=True)
    return ck
iwv._load_checkpoint_cfg = _load_with_aliases
t0 = time.time()
rays = iwv.build_seed_rays(a, device=a.device)
np.savez(a.out, **rays)
print(f'seed rays: {len(rays["seed_xyz"])} in {time.time() - t0:.0f} s; windings {rays["seed_windings"].tolist()}; dr {rays["dr_per_winding"]:.3f}; '
      f'z {rays["z_range"].tolist()}', flush=True)
