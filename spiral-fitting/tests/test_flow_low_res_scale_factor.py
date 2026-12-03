"""model_flow_field_low_res_scale_factor sets the coarse flow lattice apart
from the fine one: the coarse lattice is the fine lattice's cell count divided
by the factor along every axis, the default reproduces the fixed factor of 6
used before the setting existed, and a checkpoint written without the key
loads with that default."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checkpoint_migrations import tolerate_checkpoint_config
from config import CHECKPOINT_MODEL_SHAPE_KEYS, MODEL_STAGE_KEYS, Config
from transforms import SpiralAndTransform

KEY = 'model_flow_field_low_res_scale_factor'


def _model(field_type, **overrides):
    config = {
        'model_initial_dr_per_winding': 16.0,
        'model_flow_voxel_resolution': 8,
        'model_flow_field_type': field_type,
        'model_num_flow_stages': 1,
        'model_linear_z_resolution': 48,
        'model_gap_expander_logit_resolution': 24,
        'model_gap_expander_num_windings': 6,
        'model_gap_expander_capacity_windings': 6,
        'model_gap_expander_min_gap': 1.0,
        'model_gap_expander_softplus_bias': 4.0,
        'model_gap_expander_lr_scale': 0.3,
        'output_first_winding': 1,
        **overrides,
    }
    umbilicus = torch.zeros([5, 3])
    umbilicus[:, 0] = torch.linspace(0., 384., 5)
    return SpiralAndTransform(
        flow_integration_steps=3, flow_integration_solver='rk4',
        flow_min_corner_zyx=torch.tensor([0, -192, -192]),
        flow_max_corner_zyx=torch.tensor([384, 192, 192]),
        umbilicus_zyx=umbilicus, config=config)


def test_default_is_the_former_fixed_factor():
    assert Config().as_dict()[KEY] == 6
    field = Config.catalog()['schema']['fields'][KEY]
    assert field['type'] == 'integer' and field['minimum'] == 1
    assert field['runtime_impact'] == 'new_fit'
    assert KEY in CHECKPOINT_MODEL_SHAPE_KEYS and KEY in MODEL_STAGE_KEYS


@pytest.mark.parametrize('field_type', ['cartesian', 'bspline_cylindrical'])
def test_factor_sets_the_coarse_lattice_only(field_type):
    missing = _model(field_type)  # a config without the key, as in older callers
    default = _model(field_type, **{KEY: 6})
    four = _model(field_type, **{KEY: 4})
    assert missing.flow_field.spatial_scale_factor == 6
    assert four.flow_field.spatial_scale_factor == 4
    for model in (missing, default):
        assert [tuple(f.shape) for f in model.flow_field.flows] == \
            [tuple(f.shape) for f in default.flow_field.flows]
    # The fine lattice does not depend on the factor ...
    assert four.flow_field.flows[1].shape == default.flow_field.flows[1].shape
    # ... the coarse one does: 48 fine z cells are 8 coarse cells at 6, 12 at 4.
    assert default.flow_field.flows[0].shape[2] == 48 // 6
    assert four.flow_field.flows[0].shape[2] == 48 // 4


def test_checkpoint_without_the_key_loads_with_the_default():
    stored = Config().as_dict()
    del stored[KEY]
    checkpoint, notes = tolerate_checkpoint_config({'cfg': stored})
    assert checkpoint['cfg'][KEY] == 6
    assert any(KEY in str(note) for note in notes)
