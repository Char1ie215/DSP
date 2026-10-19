from types import SimpleNamespace

import numpy as np
import pytest

import benchmark as base
import fixed_input as fixed
import prepare


def test_only_three_reported_methods():
    assert base.METHODS == ('dsp_clf', 'dmp', 'lpvds')


def test_external_sources_match_tested_versions():
    prepare.check_sources()


@pytest.mark.parametrize('shape', ['Sshape', 'CShape', 'JShape', 'LShape', 'Sine', 'WShape'])
def test_fixed_shared_input(shape):
    path, times, metadata = fixed.prepare_input(shape, 0)
    assert path.shape == (32, 2)
    assert np.isfinite(path).all() and metadata['full_demonstration']
    np.testing.assert_allclose(np.diff(times), .05)
    assert times[-1] == pytest.approx(1.55)
    assert fixed.prepare_input(shape, 0)[2] == metadata


def test_recovery_stops_and_cost_uses_no_fabricated_trace():
    path, _, _ = fixed.prepare_input('Sshape', 0)
    controller = SimpleNamespace(method='test', path=path, dt=.05, duration=1.55,
                                 goal=path[-1], reset=lambda: None)
    controller.step = lambda x: .2*(controller.goal-x)
    result = fixed.recovery_diagnostic(controller, np.array([.06, 0.]), 200)
    trace = np.asarray(result['positions'])
    assert result['success'] and len(trace) == result['first_reentry_step']+1 < 201
    assert result['budget_normalized_goal_cost_cm2'] == pytest.approx(
        np.sum((trace[:-1]-controller.goal)**2)/200*1e4)
    controller.step = lambda x: np.zeros(2)
    failed = fixed.recovery_diagnostic(controller, np.array([.06, 0.]), 200)
    assert not failed['success'] and len(failed['positions']) == 201


def test_dsp_uses_release_clf_and_locked_target():
    path, _, _ = fixed.prepare_input('Sshape', 0)
    c = base.Controller('dsp_clf', path, .05, base.imports('dsp_clf', base.ROOT), 100)
    e = c.executor
    assert e.config.clf_projection_enabled and e.rotation_clf_enabled
    assert e.recovery_locked_phase == 31 and e.recovery_prefix_compiles == 1
    np.testing.assert_allclose(e.recovery_prefix_chunk.support_positions[:, :2], path, atol=1e-10)
    offset = np.array([.06, .02, 0.])
    point = np.r_[c.goal, 0.]+offset
    projected = e._local_clf_project_position_delta(point, offset, 31)
    required = e.config.clf_position_contraction_rate*(np.linalg.norm(offset)-e._position_clf_radius(31))*np.linalg.norm(offset)
    assert e.last_clf_applied and np.dot(offset, projected)+required <= 1e-10
    result = fixed.trajectory_diagnostic(c)
    trace = np.asarray(result['positions'])
    assert result['time_aligned_position_mse_cm2'] == pytest.approx(
        np.mean(np.sum((trace-path)**2, axis=1))*1e4)
    assert e.recovery_locked_phase == 31


def test_dmp_disturbed_measurement_and_clock():
    path, _, _ = fixed.prepare_input('Sshape', 0)
    c = base.Controller('dmp', path, .05, base.imports('dmp', base.ROOT), 100)
    fixed.reset_at(c, 0.)
    assert c.model.t == 0.
    fixed.reset_at(c, c.duration)
    a = c.step(c.goal+np.array([.06, 0.]))
    fixed.reset_at(c, c.duration)
    b = c.step(c.goal-np.array([.06, 0.]))
    assert a[0] < 0 < b[0]


def test_failed_fits_remain_in_denominator():
    row = fixed.aggregate([{'method':'dsp_clf', 'requested_repeats':3,
                            'fits':[{'status':'failed'}]}])[0]
    assert row['fit_attempted'] == 3 and row['fit_ok'] == 0
    assert row['recovery_success_all_attempts'] == 0 and row['build_ms'] is None
