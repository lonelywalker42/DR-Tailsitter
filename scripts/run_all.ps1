$ErrorActionPreference = "Stop"
python -m unittest discover -s tests -v
python -m dr_tailsitter pentagon-cruise --speed 18 --bank-max-deg 25 --output results/cruise/pentagon_cruise
python -m dr_tailsitter transition-objectives --poses-3d --output results/transition_objectives/objectives_three_way
