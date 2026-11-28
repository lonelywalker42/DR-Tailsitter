$ErrorActionPreference = "Stop"
python -m unittest discover -s tests -v
python tools/pentagon_cruise.py --speed 18 --bank-max-deg 25 --output results/cruise/pentagon_cruise
python tools/transition_objectives.py --poses-3d --output results/transition_objectives/objectives_three_way
