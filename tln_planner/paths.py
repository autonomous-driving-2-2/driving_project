"""Shared workspace defaults, with environment overrides for other machines."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
RACE_STACK = Path(os.environ.get('RACE_STACK', str(WORKSPACE / 'race_stack'))).expanduser().resolve()
MPPI_DIR = Path(os.environ.get('MPPI_PLANNER_DIR', str(WORKSPACE / 'mppi_planner'))).expanduser().resolve()
TLN_MODEL = Path(os.environ.get('TLN_MODEL_PATH', str(RACE_STACK / 'install/ofc/share/ofc/models/TLN_aug.keras'))).expanduser().resolve()
RESULTS = Path(os.environ.get('TLN_RESULTS_DIR', str(HERE / 'runs'))).expanduser().resolve()
SELECTION = HERE / 'config/selection.json'


def load_selection():
    path = RESULTS / 'selection.json'
    if not path.is_file():
        path = SELECTION
    return json.loads(path.read_text(encoding='utf-8'))
