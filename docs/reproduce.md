# Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -e ".[dev,opt]"

# five-leg cruise (reduced order, 18 m/s, 25 deg bank limit)
.venv/Scripts/python tools/pentagon_cruise.py --speed 18 --bank-max-deg 25 \
    --output results/cruise/pentagon_cruise

# minimum-time and minimum-height trajectories + 3D pose figure
.venv/Scripts/python tools/transition_objectives.py --poses-3d \
    --output results/transition_objectives/objectives_three_way

# fixed-duration minimum snap (needs casadi + ipopt)
.venv/Scripts/python tools/transition_objectives.py --solve-snap --poses-3d \
    --snap-duration 2.6476277667442987 \
    --output results/transition_objectives/objectives_three_way_T2648

# tests
.venv/Scripts/python -m unittest discover -s tests -v
```

Expected reference numbers (80 N thrust limit, forward direction):

| case | Tf (s) | Jh (m2 s) | Js (m2/s7) |
|---|---|---|---|
| minimum time | 2.344256 | 13.203 | 253,548 |
| minimum height change | 2.647628 | 0.184 | 115,871 |
| minimum snap at 2.648 s | 2.647628 | 1.498 | 9,289 |

Five-leg cruise: lap 152.58 s, maximum cross-track 8.45 m, final position within 0.4 m of the start.
