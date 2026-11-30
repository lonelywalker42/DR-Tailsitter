# Architecture and research contracts

This is a source-checkout research application. Run `pip install -e ".[dev,opt]"` from the repository root. The archived configurations, model data and results are not installed as wheel resources.

| Layer | Location | Contract |
|---|---|---|
| Physics and mathematical core | src/dr_tailsitter/{aircraft,reference,ocp,capability,solvers} | Canonical implementations; old submodules are identity-preserving aliases |
| Reusable mission primitives | src/dr_tailsitter/missions | Landing reference preparation, reduced-order cruise |
| Execution | src/dr_tailsitter/execution | Existing TVLQR and historical landing policies, with shared Riccati gain calculation |
| Experiment orchestration | experiments/missions, experiments/studies | Config loading, optimization, outputs and report generation |
| Visualization | src/dr_tailsitter/visualization | Figures, STL utilities and scene preparation |
| Legacy entry points | tools | Thin forwarding scripts; Blender-side script stays separate because it needs bpy |
| Input/archived results | configs, data/model, assets, docs/data, docs/figures, docs/reports | Unchanged paths and numerical baselines |

Run `python -m dr_tailsitter --help` for available commands. Each accepts the original arguments, e.g. `python -m dr_tailsitter pentagon-cruise --help`. Existing `python tools/*.py` entry points remain supported.

The shallow and hover tracking policies retain their original, distinct scaling conventions. The shared Riccati calculation is algebraically identical to the original. No controller weights, equations, optimization contracts, sampling or output schemas are intentionally changed. Floor comparison and tracking share their solver contract but keep their distinct sampling and metadata.

## Migration boundary

All seven core packages now live under `src/dr_tailsitter/`. New internal imports and experiment provenance use these paths. The old top-level packages remain thin compatibility shims: importing an old submodule returns the identical canonical module object, avoiding duplicate classes and caches. Historical provenance and archived outputs are not rewritten. The archived OCP configurations and data are inputs to the existing tools, not guaranteed re-solves. The capability study's historical figures/summary actions refer to an unavailable analysis package; this change does not recreate that package. Blender renders and long OCP re-solves remain separate validation tasks.

## Tests

`python -m unittest discover -s tests -v` discovers original regressions and the new unit/numerical/integration subpackages. CLI help, legacy import identity, Riccati and spline endpoint regressions, generated cruise/landing/transition artifacts, and archived scene JSON regeneration are tested without invoking long optimization or Blender. Additional numerical checks cover root/force balance, forward and actuator RHS back-substitution, independent Jet versus AD outputs, branch-local finite-difference implicit and physical-constraint Jacobians, archived candidate audit and fail-closed negative controls. CI is a software regression check, not a flight-validation claim.
