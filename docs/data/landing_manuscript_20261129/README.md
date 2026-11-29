# Landing manuscript figures (2026-11-29)

Source data for the two landing groups shown in `docs/figures/landing_manuscript_20261129/`.

| file | content |
|---|---|
| `landing_profiles_v2.npz` | the four plotted series as `(t, x, h, theta)` arrays: `base_plan`, `base_track`, `floor_plan`, `floor_seed`, `floor_track`, plus `floor_track_ref` |
| `floor_track_report.json` | TVLQR metrics for the rebuilt plans (both groups) |
| `landing_figures_report.json` | what each figure contains, pose counts and the group summary |

Provenance:

* `base_plan` / `base_track` come from `results/landing_hover/landing_hover_trace.npz`
  (hover group, target 620 m / 1.0 m, 200 Hz discrete TVLQR gains).
* `floor_plan` / `floor_seed` / `floor_track` come from
  `tools/landing_floor_track.py` (target 620 m / 2.0 m, floor `H >= 0`, continuation from
  −10 m to 0 m). The closed loop is stopped at the 6 m gate because the archived floor
  reference leaves the executable aerodynamic envelope (alpha -> ±180 deg at V ≈ 0.5 m/s)
  in its final flare; that is a property of the plan, not of the controller.
* Poses are the full CATIA STL shell (`assets/model/DR-Tailsitter.stl`) rendered with the same
  camera as the panel (`elev 22 deg`, `azim −64 deg`), so the body +x axis projects along the
  inertial +x axis.

Reproduce:

```bash
python tools/landing_manuscript_figures.py \
    --bundle docs/data/landing_manuscript_20261129/landing_profiles_v2.npz \
    --outdir results/landing_manuscript --frames 60
```

