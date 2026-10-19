# Optional Planar Field Diagnostic

A small, CPU-only diagnostic for DSP + CLF, DMP, and LPV-DS. It measures field
construction, feedback-query latency, field-only path reproduction, and recovery
from a displaced endpoint. No policy, checkpoint, MuJoCo, or robot is run.
This module is separate from the paper's LIBERO evaluation and is not installed
by the main setup script. It makes no superiority or unique real-time claim.

## Setup

Use Linux/WSL and the DSP environment installed using the root README. Create an
optional overlay instead of changing the paper environment:

```bash
conda activate dsp
python -m venv --system-site-packages .venv-field-2d
source .venv-field-2d/bin/activate
python -m pip install -r experiments/field_2d/requirements-extra.txt
python -m pip check
python experiments/field_2d/prepare.py
```

The overlay still depends on its base DSP environment. To rebuild after removing
both, first recreate DSP from the root installation files, then repeat these
commands. Additional package versions are pinned separately; every run records
installed package versions and source hashes. This is not an offline environment
image and does not include host drivers/system libraries.

`prepare.py` downloads pinned LASA, LPV-DS, DAMM, and DS optimization repositories
to ignored `data/` and `thirdparty/` folders. Existing checkouts at other revisions
are rejected, never reset. It applies the documented LPV-DS patch and checks
normalized source hashes and the six input MAT files against the tested sources.
No upstream code or dataset is bundled or relicensed by this module.

## Run

From the repository root, first run one input and one fit per method:

```bash
python experiments/field_2d/fixed_input.py \
  --shapes Sshape --demos 0 --repeats 1 --queries 20 \
  --output outputs/field_2d_smoke
```

For the complete fixed-input diagnostic:

```bash
python experiments/field_2d/fixed_input.py --output outputs/field_2d_full
python -m pytest -q -o pythonpath=experiments/field_2d:src experiments/field_2d/test_field_2d.py
```

Outputs must be new directories. Optional flags: `--methods dsp_clf dmp lpvds`,
`--shapes`, `--demos`, `--repeats`, `--queries`, and per-case `--timeout` (seconds).
All counts must be positive; source/data checks happen before launching workers.
There is no linear-attractor comparator in this module.

Outputs include per-case logs and raw traces, `manifest.json`, `summary.json`,
`comparison.md`, and `trajectory_diagnostic.png`. Nonconvergence is a recorded
outcome, not a process failure. Failed fits/timeouts remain in counts and produce
a nonzero exit status. Timing/quality means condition on completed fits.

## Protocol and Limits

- Six LASA shapes (Sshape, CShape, JShape, LShape, Sine, WShape), demos 0/1/2.
  Each full demonstration is scaled to 0.30 m maximum extent and resampled at
  32 uniformly spaced times spanning 1.55 s. All methods get identical arrays.
  This is not curvature-adaptive input sampling.
- Three fresh fits after a discarded warmup and 100 timed queries per fit.
  Numerical libraries use one CPU thread. Constructors, fitting, and DSP prefix
  construction are timed; imports, IO, and plots are excluded. DSP's separate
  `lock_and_prefix_ms` is already part of build time, not an additional cost.
- DSP uses the released locked-prefix executor, including position/rotation CLF,
  field speed gain 2 and native displacement-to-command conversion. DSP retains
  full SE(3) operations on planar inputs; baselines are native 2D. This is an
  implementation comparison, not dimension-matched algorithmic complexity.
- DMP uses ten bases per coordinate and its official RK4-Cython integrator.
  LPV-DS uses DAMM's default fitting and CVXPY optimization. Solver names/statuses
  are saved. Component counts and gains are not tuned to equalize these methods.
- Field-only reproduction starts at the first point and runs 31 ideal position
  updates. Time-aligned position MSE and teacher-forced one-step displacement MSE
  are separate. DMP starts at clock zero; DSP keeps its terminal recovery target
  locked. **This is NOT normal DSP execution:** the policy normally issues native
  commands, not the recovery field. It is not an internal training-loss metric.
- Recovery begins at four +/-6 cm endpoint offsets with a 200-step/10 s budget.
  DMP starts at the terminal clock. Stop at two consecutive distances <=5 mm.
  Shared displacement cap: 5 cm per axis, preserving direction. The ideal plant
  applies displacements directly, without robot dynamics, contact, or replanning.
- Errors are squared Euclidean distances in cm^2, without dividing by dimension.
  Until-stop MSE averages only observed positions. Common-budget recovery cost
  sums pre-step squared goal errors and divides by 200, assigning zero cost
  after success. That cost is not a measured fixed-duration trajectory MSE.
- Oscillation/nonconvergence has been observed with the released DSP settings
  in this synthetic harness. CLF activation alone does not establish discrete
  rollout convergence. Do not use this test as a nominal policy success-rate
  comparison or assume that completing a run means recovery succeeded.

## External Sources and Local Patches

Commit pins are in `prepare.py`. DMP uses
[movement_primitives](https://github.com/dfki-ric/movement_primitives) 0.9.1.
Data come from [LASA](https://github.com/epfl-lasa/LASAHandwritingDataset).
[LPV-DS](https://github.com/penn-figueroa-lab/lpvds) uses
[DAMM](https://github.com/sunan-sun/damm) and
[dsopt](https://github.com/sunan-sun/dsopt). Their upstream terms apply.

`lpvds.patch` explicitly preserves three changes already present in the local
baseline used for the exploratory tests:

1. Use `compute_gamma` instead of calling DAMM's `logProb` array as a function.
2. Keep Gaussian log-probability arrays two-dimensional for a single query.
3. Write the positive-definite margin as `P >> 1e-3 * I`, not a broadcast scalar.

The third change alters the constraint's interpretation and is not just an API
rename. This comparator is upstream LPV-DS **with this patch**, not untouched
upstream code. No covariance repair or failed-fit substitution is performed.

The source adapter and metrics were extracted from the exploratory research
benchmark; old variable-point-count sweeps and their raw outputs are not bundled.

## Module Validation

On 2026-10-19, 12 optional tests and all 244 existing release tests passed.
Six cases (Sshape/CShape, demo 0, seed 100, all three methods) completed; their
input hashes, MSEs and recovery outcomes matched the research runner within
1e-10 numerical tolerance. Tested in the existing Python 3.10.20 WSL benchmark
environment, not a newly rebuilt cluster environment. This packaging check does
not resolve the synthetic recovery limitations or establish paper performance.
