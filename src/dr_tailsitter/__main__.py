"""Run research tasks from the source checkout without importing optional renderers eagerly."""
import argparse
from importlib import import_module
import sys
from dr_tailsitter.paths import ROOT

COMMANDS = {
    "landing-mission": "experiments.missions.landing_mission",
    "landing-hover": "experiments.missions.landing_hover",
    "landing-floor-compare": "experiments.missions.landing_floor_compare",
    "landing-floor-track": "experiments.missions.landing_floor_track",
    "pentagon-cruise": "experiments.missions.pentagon_cruise",
    "transition-objectives": "experiments.missions.transition_objectives",
    "stl-visuals": "dr_tailsitter.visualization.stl_visuals",
    "landing-vertical-scene": "dr_tailsitter.visualization.landing_vertical_scene",
    "landing-manuscript-figures": "dr_tailsitter.visualization.landing_manuscript_figures",
    "capability": "experiments.studies.capability"
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS, help="research task")
    if not args or args[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    command = parser.parse_args(args[:1]).command
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return import_module(COMMANDS[command]).main(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
