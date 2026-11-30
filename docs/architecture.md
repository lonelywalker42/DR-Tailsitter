# Architecture and research contracts

This is a source-checkout research application. Run `pip install -e ".[dev,opt]"` from the repository root. The archived configurations, model data and results are not installed as wheel resources.

| Layer | Location | Contract |
|---|---|---|
| Physics and mathematical core | src/dr_tailsitter/{aircraft,reference,ocp,capability,solvers} | Single canonical package namespace |
| Reusable mission primitives | src/dr_tailsitter/missions | Landing reference preparation, reduced-order cruise |
| Execution | src/dr_tailsitter/execution | Existing TVLQR and historical landing policies, with shared Riccati gain calculation |
| Experiment orchestration | experiments/missions, experiments/studies | Config loading, optimization, outputs and report generation |
| Visualization | src/dr_tailsitter/visualization | Figures, STL utilities and scene preparation |
| CLI | src/dr_tailsitter/__main__.py | Single supported research command dispatcher |
| External renderer | tools/blender_render_scene.py | Blender-specific entry point; requires bpy |
| Input/archived results | configs, data/model, assets, docs/data, docs/figures, docs/reports | Unchanged paths and numerical baselines |

Run `python -m dr_tailsitter --help` for available commands. Each accepts its documented arguments, e.g. `python -m dr_tailsitter pentagon-cruise --help`.

The shallow and hover tracking policies retain their original, distinct scaling conventions. The shared Riccati calculation is algebraically identical to the original. No controller weights, equations, optimization contracts, sampling or output schemas are intentionally changed. Floor comparison and tracking share their solver contract but keep their distinct sampling and metadata.

## Migration boundary

All seven core packages now live under `src/dr_tailsitter/`. New internal imports and experiment provenance use these paths. The old top-level packages and redundant script adapters have been removed; import only through `dr_tailsitter.*` and run research commands through `python -m dr_tailsitter`. The package finder explicitly includes only the canonical namespace. External code and older serialized Python objects referring to obsolete module names must be migrated before reuse. Historical provenance and archived outputs are not rewritten. The archived OCP configurations and data are inputs to the existing tools, not guaranteed re-solves. The capability study's historical figures/summary actions refer to an unavailable analysis package; this change does not recreate that package. Blender renders and long OCP re-solves remain separate validation tasks.

## Tests

`python -m unittest discover -s tests -v` discovers original regressions and the new unit/numerical/integration subpackages. CLI help, canonical package layout, absence of legacy imports, Riccati and spline endpoint regressions, generated cruise/landing/transition artifacts, and archived scene JSON regeneration are tested without invoking long optimization or Blender. Additional numerical checks cover root/force balance, forward and actuator RHS back-substitution, independent Jet versus AD outputs, branch-local finite-difference implicit and physical-constraint Jacobians, archived candidate audit and fail-closed negative controls. CI is a software regression check, not a flight-validation claim.
