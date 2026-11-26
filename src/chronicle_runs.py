"""Run folders of main.py --dataset chronicle and the prediction files in them (used by ablation.py and inference.py)."""
import re

ALL_DAYS_NAME = 'predictions_test_all_days.csv' # every test day with a target
DRAWS_NAME = 'predictions_test.csv'             # num_eval_draws random test days per patient
SCALED_UNITS_WARNING = 'predictions are saved in the scaled units'  # main.py, no Chronicle label scaler
EXTERNAL_SCALED_UNITS_WARNING = 'predictions are saved in the units of the model output'  # external_validation.py

# ...|target:<target>|train_frac:...|run:<run>
RUN_DIR_PATTERN = re.compile(r'\|target:(?P<target>.+?)\|train_frac:.*\|run:(?P<run>[^|]+)$')


def find_runs(results_dir):
    """(target, run tag, run folder) of every run folder of main.py --dataset chronicle, sorted by folder name."""
    runs = []
    for run_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        match = RUN_DIR_PATTERN.search(run_dir.name)
        if match:
            runs.append((match['target'], match['run'], run_dir))
    return runs


def saved_in_scaled_units(run_dir):
    """Whether the log of a run says that its regression predictions were saved in the scaled units."""
    log = run_dir/'log.txt'
    if not log.is_file():
        return False
    text = log.read_text(errors='replace')
    return SCALED_UNITS_WARNING in text or EXTERNAL_SCALED_UNITS_WARNING in text
