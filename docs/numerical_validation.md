# Numerical validation contract

Run the full suite from an editable checkout:

```bash
python -m pip install -e ".[dev,opt]"
python -m unittest discover -s tests -v
```

## Scope and criteria

- Inverse: compare the reconstructed regular root against the all-root search; check force residual (1e-6 N) and forward planning/execution RHS (atol and rtol 1e-7). Include the archived 18 m/s constant-maneuver query and a nonzero-jet query.
- Implicit kernel: compare all 15 output fields with the independent Jet reconstruction on the same anchor (rtol 2e-7, atol 2e-8).
- Jacobians: perturb all 10 local variables with central steps 2e-5 max(1, abs(x_j)); compare both the 15-by-10 output Jacobian and normalized physical constraint rows (rtol 2e-4, atol 2e-5). Require regular-root identity and the same elevator interpolation interval across each stencil. This is a smooth local check, not a test at folds or kinks.
- Audit: reconstruct the archived accepted 80 N forward Jt case; test independent time-grid coverage, task contract, full audit, wrong decision duration, unknown inverse queries, and rejection of physical violations. No new optimality claim is made.
- Namespace integrity: import all canonical core modules, verify the single package layout, check the Blender-only tools directory, assert canonical serialization and model data resolution, and reject obsolete absolute imports in active Python sources using AST inspection. Verify CLI help for all ten commands.

The pentagon cruise is also executed as a dedicated CI step on Python 3.11 with the default CLI arguments. It uploads the generated NPZ, JSON and figures as a workflow artifact. Existing integration tests check baseline lap time and cross-track error. The cruise is a reduced-order numerical experiment, not a six-DOF flight test.

The tests sample representative cases; they do not certify the entire aerodynamic domain, all root branches, all nonsmooth points, or all full OCP solves. Archived inputs are retained unchanged.
