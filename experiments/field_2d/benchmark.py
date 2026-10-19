"""Planar field-construction microbenchmark using unmodified released DSP code."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
import types

# Set before importing numerical libraries, including in worker subprocesses.
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MPLBACKEND'] = 'Agg'

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METHODS = ('dsp_clf', 'dmp', 'lpvds')
Q = np.array([0., 0., 0., 1.])
SOLVER_CALLS = []


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def imports(method, dsp_root):
    if method == 'dsp_clf':
        sys.path.insert(0, str(Path(dsp_root) / 'src'))
        from ns_gaussian_ds_policy.endpoint_field import EndpointFieldConfig, compile_endpoint_field_plan
        from ns_gaussian_ds_policy.autonomous_se3_field import AutonomousSE3FitConfig
        from ns_gaussian_ds_policy.libero_hybrid_ds import ProjectedPhaseHybridExecutor
        from ns_gaussian_ds_policy.libero_paired_hybrid_profiles import LAST_SAFE_V1_VALUES
        return (EndpointFieldConfig, compile_endpoint_field_plan, AutonomousSE3FitConfig,
                ProjectedPhaseHybridExecutor, LAST_SAFE_V1_VALUES)
    if method == 'dmp':
        from movement_primitives.dmp import DMP
        return DMP
    if method == 'lpvds':
        # Avoid colliding with this research repository's own 'src' namespace.
        package = types.ModuleType('_bench_lpvds')
        package.__path__ = [str(ROOT / 'thirdparty/lpvds/src')]
        sys.modules[package.__name__] = package
        return importlib.import_module('_bench_lpvds.lpvds_class').lpvds_class
    raise ValueError(f'Unsupported method: {method}')


class Controller:
    def __init__(self, method, path, dt, api, seed):
        self.method, self.path, self.dt = method, path, dt
        self.goal = path[-1].copy()
        self.duration = (len(path) - 1) * dt
        self.info = {}
        if method == 'dsp_clf':
            Config, compile_plan, Fit, Executor, preset = api
            self.config = Config(
                replan_after_targets=len(path)-1, max_plan_steps=1000,
                gripper_contact_progress=False, gripper_close_transition_replan=False,
                gripper_command_mode='spatial_progress', max_rotation_action=0.5,
                min_sigma=preset['center_field_min_sigma'],
                clf_projection_enabled=True, clf_projection_mode='smooth_tube',
                clf_position_tube_radius=preset['tube_radius'],
                clf_position_contraction_rate=preset['tube_contraction_rate'],
                preserve_field_direction_on_saturation=True,
            )
            xyz = np.column_stack([path, np.zeros(len(path))])
            commands = np.zeros((len(path)-1, 7))
            commands[:, :3] = np.diff(xyz, axis=0) / self.config.position_action_scale
            commands[:, 6] = -1
            plan = compile_plan(commands, xyz[0], Q, self.config)
            self.executor = Executor(
                plan, commands[:, :6], config=self.config,
                fit_config=Fit(support_interpolation_rcond=preset['support_interpolation_rcond']),
                recovery_field_source='geometry', recovery_target_mode='support_confidence_prefix',
                recovery_anchor_mode='observed_perturbation_start',
                freeze_recovery_phase=True, autonomous_chunk_reentry=True,
                replan_on_recovery_reentry=True, max_recovery_steps=0,
                position_reentry_radius=preset['phase_position_reentry_radius'],
                observed_anchor_reentry_radius=preset['hybrid_observed_anchor_reentry_radius'],
                rotation_clf_enabled=True, rotation_clf_tube_radius=preset['hybrid_rotation_clf_radius'],
                field_speed_gain=preset['hybrid_field_speed_gain'],
                recovery_trigger_mode='support_and_state_innovation',
                require_state_innovation=True, nominal_fusion_mode='native_action',
            )
            # The trigger is supplied for every method: this isolates recovery, not detection.
            begin = perf_counter_ns()
            phase = len(path)-1
            self.executor.register_observed_recovery_anchor(xyz[-1], Q, phase=phase)
            self.executor._begin_recovery(0.06, 0., phase)
            self.info['lock_and_prefix_ms'] = (perf_counter_ns()-begin)/1e6
        elif method == 'dmp':
            self.model = api(n_dims=2, execution_time=self.duration, dt=dt,
                             n_weights_per_dim=10, int_dt=dt/10)
            self.model.imitate(np.arange(len(path))*dt, path)
        elif method == 'lpvds':
            velocity = np.gradient(path, dt, axis=0)
            self.model = api(path, velocity, self.goal[None])
            self.model.damm.rng = np.random.default_rng(seed)
            self.model.begin()
            if not np.all(np.isfinite(self.model.A)):
                raise ValueError('Nonfinite LPV-DS fit')
        else:
            raise ValueError(f'Unsupported method: {method}')
        self.reset()

    def diagnostics(self):
        if self.method == 'dsp_clf':
            e = self.executor
            return {**self.info, 'field_config': asdict(e.config),
                    'fit_config': asdict(e.fit_config), 'embedded_dimensions': 3,
                    'orientation_fixed': True, 'clf_enabled': e.config.clf_projection_enabled,
                    'locked_phase': e.recovery_locked_phase,
                    'prefix_start': e.recovery_prefix_start, 'prefix_end': e.recovery_prefix_end,
                    'prefix_compiles': e.recovery_prefix_compiles,
                    'prefix_supports': e.recovery_prefix_chunk.num_supports if e.recovery_prefix_chunk else 0}
        if self.method == 'lpvds':
            P = self.model.ds_opt.P
            return {'components': int(self.model.K), 'min_P_eigenvalue': float(np.linalg.eigvalsh(P).min()),
                    'max_lyapunov_eigenvalue': float(max(np.linalg.eigvalsh(A.T@P+P@A).max() for A in self.model.A)),
                    'solver_calls': SOLVER_CALLS[-2:]}
        if self.method == 'dmp':
            return {'basis_functions_per_dimension': 10, 'duration_s': self.duration,
                    'recovery_start_time_s': self.duration, 'step_function': 'rk4-cython'}
        raise ValueError(f'Unsupported method: {self.method}')

    def reset(self):
        self.velocity = np.zeros(2)
        if self.method == 'dmp':
            self.model.reset()
            self.model.t = self.duration
            self.model.initialized = True

    def step(self, position):
        if self.method == 'dsp_clf':
            result = self.executor._issue_field(np.r_[position, 0.], Q, mutate_state=False)
            delta = result.action[:2].astype(float) * self.config.position_action_scale
        elif self.method == 'lpvds':
            next_position, _, _ = self.model._step(position[None], self.dt)
            delta = next_position[0] - position
        elif self.method == 'dmp':
            # The library step integrates internal state; synchronize the disturbed measurement.
            self.model.current_y = position.copy()
            self.model.current_yd = self.velocity.copy()
            nxt, velocity = self.model.step(position, self.velocity)
            delta = nxt-position
        else:
            raise ValueError(f'Unsupported method: {self.method}')
        # Common direction-preserving Cartesian step cap, matching DSP's 5 cm/axis cap.
        ratio = max(1., float(np.max(np.abs(delta)))/0.05)
        delta = delta/ratio
        if self.method == 'dmp':
            self.velocity = velocity/ratio
        return delta


def polyline_distances(points, path):
    edge = np.diff(path, axis=0)
    delta = points[:, None] - path[:-1][None]
    s = np.clip(np.sum(delta*edge, axis=2)/np.maximum(np.sum(edge*edge, axis=1), 1e-20), 0, 1)
    return np.linalg.norm(delta-s[:, :, None]*edge, axis=2).min(axis=1)


def stats(values):
    if not values:
        return None
    return {'count': len(values), 'median': float(np.median(values)),
            'p95': float(np.quantile(values, .95)), 'mean': float(np.mean(values))}
