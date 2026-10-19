"""Fixed-input field benchmark; reconstruction diagnostics are not nominal DSP."""
from __future__ import annotations

import argparse
from functools import wraps
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
import traceback

# benchmark establishes single-thread environment variables before numpy imports.
import benchmark as base
import numpy as np
from scipy.io import loadmat


def prepare_input(shape, demo, n=32, duration=1.55):
    source = base.ROOT/'data/lasa/raw/DataSet'/f'{shape}.mat'
    raw = np.atleast_1d(loadmat(source, squeeze_me=True, struct_as_record=False)['demos'])[demo]
    positions = np.asarray(raw.pos, dtype=float).T
    raw_time = np.asarray(raw.t, dtype=float).reshape(-1)
    if len(raw_time) != len(positions) or np.any(np.diff(raw_time) <= 0):
        raise ValueError('LASA timestamps must increase strictly')
    scale = .30/np.max(np.ptp(positions, axis=0))
    positions = (positions-positions[0])*scale
    normalized_time = (raw_time-raw_time[0])/(raw_time[-1]-raw_time[0])
    times = np.linspace(0., duration, n)
    path = np.column_stack([np.interp(times/duration, normalized_time, positions[:, j]) for j in range(2)])
    return path, times, {
        'shape':shape,'demo':demo,'n':n,'duration_s':duration,'dt_s':duration/(n-1),
        'full_demonstration':True,'source_sha256':base.sha(source),
        'prepared_sha256':hashlib.sha256(path.tobytes()+times.tobytes()).hexdigest(),
        'max_original_bbox_extent_m':.30,
    }


def reset_at(controller, clock):
    controller.reset()
    if controller.method == 'dmp':
        controller.model.t = clock


def trajectory_diagnostic(controller):
    """Same start, clock, number of steps, and target positions for all methods."""
    path, dt = controller.path, controller.dt
    reset_at(controller, 0.)
    positions = [path[0].copy()]
    active = 0
    for _ in range(len(path)-1):
        positions.append(positions[-1]+controller.step(positions[-1]))
        if controller.method == 'dsp_clf':
            active += int(controller.executor.last_clf_applied)
    positions = np.array(positions)
    if not np.isfinite(positions).all():
        raise ValueError('Nonfinite field-only trajectory')
    squared = np.sum((positions-path)**2, axis=1)
    # Independently evaluate each teacher-forced input, not the free rollout.
    target_delta = np.diff(path, axis=0)
    observed_velocity = np.gradient(path, dt, axis=0)
    predicted = []
    for i, position in enumerate(path[:-1]):
        reset_at(controller, i*dt)
        if controller.method == 'dmp':
            controller.velocity = observed_velocity[i].copy()
        predicted.append(controller.step(position))
    residual = np.asarray(predicted)-target_delta
    return {
        'time_aligned_position_mse_cm2':float(squared.mean()*1e4),
        'one_step_displacement_mse_cm2':float(np.mean(np.sum(residual**2, axis=1))*1e4),
        'geometric_path_mse_cm2':float(np.mean(base.polyline_distances(positions,path)**2)*1e4),
        'endpoint_error_cm':float(np.linalg.norm(positions[-1]-path[-1])*100),
        'clf_active_steps':active,'positions':positions.tolist(),
        'teacher_forced_deltas':np.asarray(predicted).tolist(),
    }


def recovery_diagnostic(controller, offset, steps):
    reset_at(controller, controller.duration)
    x = controller.goal+offset
    points = [x.copy()]
    first_reentry, stable, active = None, 0, 0
    for k in range(steps):
        x = x+controller.step(x)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite recovery rollout')
        points.append(x.copy())
        stable = stable+1 if np.linalg.norm(x-controller.goal) <= .005 else 0
        if stable == 2 and first_reentry is None:
            first_reentry = k+1
        if controller.method == 'dsp_clf':
            active += int(controller.executor.last_clf_applied)
        if first_reentry is not None:
            break
    points = np.array(points)
    return {
        'success':stable >= 2,'first_reentry_step':first_reentry,
        'observed_goal_mse_cm2':float(np.mean(np.sum((points-controller.goal)**2,axis=1))*1e4),
        'observed_path_mse_cm2':float(np.mean(base.polyline_distances(points,controller.path)**2)*1e4),
        # Absorbing success is a cost convention, not fabricated post-recovery motion.
        'budget_normalized_goal_cost_cm2':float(np.sum((points[:-1]-controller.goal)**2)/steps*1e4),
        'simulated_steps':len(points)-1,'budget_steps':steps,
        'recovery_time_s':first_reentry*controller.dt if first_reentry is not None else None,
        'final_error_cm':float(np.linalg.norm(points[-1]-controller.goal)*100),
        'clf_active_steps':active,'positions':points.tolist(),
    }


def run_worker(args):
    from threadpoolctl import threadpool_info, threadpool_limits
    api = base.imports(args.method,args.dsp_root)
    threadpool_limits(1)
    if args.method == 'lpvds':
        import cvxpy as cp
        original = cp.Problem.solve
        @wraps(original)
        def recorded(problem,*a,**kw):
            result = original(problem,*a,**kw)
            base.SOLVER_CALLS.append({'solver':problem.solver_stats.solver_name,'status':problem.status})
            return result
        cp.Problem.solve = recorded
    path, times, metadata = prepare_input(args.shape,args.demo,args.points,args.duration)
    record = {'method':args.method,'input':metadata,'reference_path':path.tolist(),
              'times_s':times.tolist(),'threadpools':threadpool_info(),'fits':[]}
    dt = metadata['dt_s']
    np.random.seed(0)
    try:
        base.Controller(args.method,path,dt,api,0)
    except (Exception,SystemExit) as error:
        record['warmup_error'] = repr(error)
    base.dump(args.output,record)
    offsets = np.array([[.06,0],[-.06,0],[0,.06],[0,-.06]])
    for seed in range(100,100+args.repeats):
        item = {'seed':seed}
        np.random.seed(seed)
        started = perf_counter_ns()
        try:
            controller = base.Controller(args.method,path,dt,api,seed)
            item['build_ms'] = (perf_counter_ns()-started)/1e6
            item['diagnostics'] = controller.diagnostics()
            timings = []
            for k in range(args.queries):
                reset_at(controller,controller.duration)
                point = path[-1]+offsets[k%4]
                start = perf_counter_ns()
                command = controller.step(point)
                timings.append((perf_counter_ns()-start)/1e3)
                if not np.isfinite(command).all():
                    raise ValueError('Nonfinite command')
            item['query_us'] = timings
            item['trajectory_diagnostic'] = trajectory_diagnostic(controller)
            item['recovery_diagnostic'] = [recovery_diagnostic(controller,o,args.recovery_steps) for o in offsets]
            item['status'] = 'ok'
        except (Exception,SystemExit) as error:
            item.update(status='failed',error=repr(error),traceback=traceback.format_exc())
        record['fits'].append(item)
        base.dump(args.output,record)


def aggregate(records):
    rows = []
    for method in base.METHODS:
        cases = [r for r in records if r['method']==method]
        if not cases:
            continue
        fits = [f for r in cases for f in r['fits'] if f['status']=='ok']
        attempted = sum(r['requested_repeats'] for r in cases)
        recovery = [t for f in fits for t in f['recovery_diagnostic']]
        mean = lambda values: float(np.mean(values)) if values else None
        rows.append({
            'method':method,'unique_inputs':len(cases),'fit_ok':len(fits),'fit_attempted':attempted,
            'build_ms':base.stats([f['build_ms'] for f in fits]),
            'query_us':base.stats([v for f in fits for v in f['query_us']]),
            'lock_and_prefix_ms':base.stats([f['diagnostics']['lock_and_prefix_ms'] for f in fits if 'lock_and_prefix_ms' in f['diagnostics']]),
            'time_aligned_position_mse_cm2':mean([f['trajectory_diagnostic']['time_aligned_position_mse_cm2'] for f in fits]),
            'one_step_displacement_mse_cm2':mean([f['trajectory_diagnostic']['one_step_displacement_mse_cm2'] for f in fits]),
            'recovery_observed_goal_mse_cm2':mean([t['observed_goal_mse_cm2'] for t in recovery]),
            'recovery_observed_path_mse_cm2':mean([t['observed_path_mse_cm2'] for t in recovery]),
            'recovery_goal_cost_cm2':mean([t['budget_normalized_goal_cost_cm2'] for t in recovery]),
            'successful_recovery_time_s':base.stats([t['recovery_time_s'] for t in recovery if t['success']]),
            'recovery_success_all_attempts':sum(t['success'] for t in recovery)/(4*attempted),
            'clf_active_recovery_steps':sum(t['clf_active_steps'] for t in recovery),
        })
    return rows


def artifacts(output,records):
    import matplotlib.pyplot as plt
    shapes = list(dict.fromkeys(r['input']['shape'] for r in records))
    methods = [m for m in base.METHODS if any(r['method']==m for r in records)]
    fig, axes = plt.subplots(len(shapes),len(methods),figsize=(4*len(methods),3*len(shapes)),squeeze=False)
    for row,shape in enumerate(shapes):
        for column,method in enumerate(methods):
            ax = axes[row,column]
            case = next((r for r in records if r['input']['shape']==shape and r['method']==method),None)
            ax.set_title(f'{shape}: {method}')
            ax.set_aspect('equal')
            if case:
                path = np.array(case['reference_path'])
                ax.plot(*path.T,'k--',linewidth=1,label='Reference')
                fit = next((f for f in case['fits'] if f['status']=='ok'),None)
                if fit:
                    trace = np.array(fit['trajectory_diagnostic']['positions'])
                    ax.plot(*trace.T,color='#168a89',linewidth=1.5,label='Field-only execution')
                ax.scatter(*path[-1],color='black',marker='*',s=40)
            ax.set_xlabel('x (m)')
            ax.set_ylabel('y (m)')
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Field-only trajectory diagnostic (NOT normal DSP policy execution)')
    fig.tight_layout()
    fig.savefig(output/'trajectory_diagnostic.png',dpi=130)
    plt.close(fig)
    rows = aggregate(records)
    lines = ['# Fixed-Input Results','',
             'All inputs: 32 positions, 1.55 s total duration, 0.05 s timestep. Full LASA demonstrations.',
             f"{len(shapes)} shapes; {len({(r['input']['shape'],r['input']['demo']) for r in records})} unique inputs; "
             f"{sum(r['requested_repeats'] for r in records)} attempted fits across methods. Single CPU thread; no policy inference.",
             'DSP is the released full SE(3) locked-terminal recovery field with CLF on planar inputs.',
             'Position MSE below uses a field-only diagnostic started at the trajectory start, not normal DSP.',
             'DSP nominal execution uses native policy commands and is NOT measured by that diagnostic.',
             'Means of squared Euclidean errors, cm^2, not divided by coordinate count.',
             'Recovery uses a separate 200-step budget after a 6 cm endpoint displacement.',
             'Stop at two consecutive positions within 5 mm; no post-recovery trajectory is simulated.',
             'Recovery cost = sum of pre-step squared goal errors / 200, with zero cost after success.',
             'This absorbing-success cost is not a measured fixed-duration trajectory MSE.',
             'Build/query medians below; raw samples and P95 in summary.json. Failed fits stay in counts.', '',
             '| Method | Fits | Build (ms) | Query (us) | Field-only position MSE (cm^2) | One-step MSE (cm^2) | Recovery goal cost (cm^2) | Recovery success |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        if r['fit_ok']:
            lines.append(f"| {r['method']} | {r['fit_ok']}/{r['fit_attempted']} | {r['build_ms']['median']:.3f} | {r['query_us']['median']:.3f} | {r['time_aligned_position_mse_cm2']:.3f} | {r['one_step_displacement_mse_cm2']:.3f} | {r['recovery_goal_cost_cm2']:.3f} | {r['recovery_success_all_attempts']:.1%} |")
        else:
            lines.append(f"| {r['method']} | 0/{r['fit_attempted']} | unavailable | unavailable | unavailable | unavailable | unavailable | 0% |")
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dsp-root',type=Path,default=base.ROOT)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shapes',nargs='+',default=['Sshape','CShape','JShape','LShape','Sine','WShape'])
    p.add_argument('--demos',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--methods',nargs='+',choices=base.METHODS,default=list(base.METHODS))
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--queries',type=int,default=100)
    p.add_argument('--timeout',type=float,default=120)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--method',choices=base.METHODS,help=argparse.SUPPRESS)
    p.add_argument('--shape',help=argparse.SUPPRESS)
    p.add_argument('--demo',type=int,help=argparse.SUPPRESS)
    args=p.parse_args()
    args.points,args.duration,args.recovery_steps=32,1.55,200
    if args.repeats<1 or args.queries<1 or args.timeout<=0:
        p.error('Counts and timeout must be positive')
    if args.worker:
        run_worker(args)
        return
    if len(set(args.methods)) != len(args.methods) or len(set(args.shapes)) != len(args.shapes) or len(set(args.demos)) != len(args.demos):
        p.error('Duplicate methods, shapes, or demonstrations are not allowed')
    from prepare import check_sources
    check_sources(include_lpvds='lpvds' in args.methods)
    for shape in args.shapes:
        for demo in args.demos:
            prepare_input(shape, demo, args.points, args.duration)
    args.output.mkdir(parents=True,exist_ok=False)
    files = list((args.dsp_root/'src/ns_gaussian_ds_policy').glob('*.py'))
    files += list((base.ROOT/'thirdparty/lpvds/src').rglob('*.py'))
    files += list(Path(__file__).parent.glob('*.py'))
    base.dump(args.output/'manifest.json',{
        'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'sources':{str(f):base.sha(f) for f in files},
        'platform':platform.platform(),'python':sys.version,
        'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        'cpuinfo':Path('/proc/cpuinfo').read_text(),
        'scope':'Fixed-input field construction. No policy, no multi-candidate support. '
                'DSP retains 3D orientation cost; other methods use 2D. '
                'Locked-terminal CLF is retained in the field-only trajectory diagnostic. '
                'Do not label this diagnostic nominal DSP performance or internal regression training loss.',
    })
    records=[]
    for shape in args.shapes:
        for demo in args.demos:
            path,times,metadata=prepare_input(shape,demo,args.points,args.duration)
            for method in args.methods:
                name=f'{shape}_demo{demo}_{method}'
                target=args.output/(name+'.json')
                command=[sys.executable,str(Path(__file__).resolve()),'--worker','--method',method,
                         '--dsp-root',str(args.dsp_root),'--output',str(target),'--shape',shape,
                         '--demo',str(demo),'--repeats',str(args.repeats),'--queries',str(args.queries)]
                print('Running '+name,flush=True)
                with (args.output/(name+'.log')).open('w') as log:
                    try:
                        status=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout).returncode
                    except subprocess.TimeoutExpired:
                        status='timeout'
                record=json.loads(target.read_text()) if target.exists() else {
                    'method':method,'input':metadata,'reference_path':path.tolist(),'times_s':times.tolist(),'fits':[]}
                record.update(process_status=status,requested_repeats=args.repeats)
                base.dump(target,record)
                records.append(record)
                base.dump(args.output/'summary.json',aggregate(records))
                print(name+': '+str([f['status'] for f in record['fits']]),flush=True)
    artifacts(args.output,records)
    if any(r['process_status'] != 0 or len(r['fits']) != args.repeats or any(f['status'] != 'ok' for f in r['fits']) for r in records):
        raise SystemExit('Some cases failed; retained logs and partial results in the output folder.')


if __name__=='__main__':
    main()
