"""Inference only: adds the raw test predictions to finished run folders of main.py --dataset chronicle.

For every run the best checkpoint is evaluated on the test split exactly as at the end of main.py (same days:
seed and num_eval_draws of the run, everything from its inference.pkl), and

    predictions_test_raw.csv             (next to predictions_test.csv)
    predictions_test_all_days_raw.csv    (next to predictions_test_all_days.csv)

are written: same rows and columns, but in the units of the model output instead of mapped back with the label
scaler (evaluator_survival.py). Nothing else in the run folder is changed, the log goes to log_inference.txt.
Each existing predictions file must be reproduced, otherwise the raw file is not written and the run is reported as
failed (e.g. chronicle.pkl was preprocessed again since the training).

    cd src && python inference.py                                     # every finished run in ../outputs/chronicle
    cd src && python inference.py --targets label_febrile_neutropenia_21d
    cd src && python inference.py --run_dir '<run folder>'            # one run; quote it, the name contains |
On the cluster: sbatch scripts/inference.sbatch, with the same arguments.
"""
import argparse
import pickle
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ablation import same_norm, unusable
from dataset_chronicle import ChronicleDataset
from evaluator_survival import SurvivalEvaluator
from modeling_strats import Strats
from overall_evaluation import ALL_DAYS_NAME, DRAWS_NAME, RUN_DIR_PATTERN, find_runs
from utils import Logger


def raw_name(name):
    return name[:-len('.csv')]+'_raw.csv'


def check_reproduced(old_path, new_path):
    """The existing predictions and the ones of this inference must be the same, up to GPU / batching noise."""
    old, new = pd.read_csv(old_path), pd.read_csv(new_path)
    assert list(old.columns)==list(new.columns) and len(old)==len(new), \
        old_path.name+': '+str(len(old))+' rows, now '+str(len(new))+', or other columns'
    for col in old.columns:
        if col in ['patient_id', 'draw', 'day']:
            same = (old[col]==new[col]).all()
        else:
            tol = 1e-3*(np.nanstd(old[col])+1e-6)
            same = np.allclose(old[col], new[col], rtol=1e-4, atol=tol, equal_nan=True)
        assert same, old_path.name+': column '+col+' is not reproduced'


def get_dataset(args, cache):
    """The test data of a run, reused for the next run of the same target."""
    key = (args.dataset, args.target, args.train_frac, args.seed, args.num_eval_draws, args.max_obs)
    if cache.get('key')!=key:
        cache.clear() # free the previous one first
        cache.update(dataset=ChronicleDataset(args), key=key)
    return cache['dataset']


def infer(target, run_dir, device, cache):
    with open(run_dir/'inference.pkl', 'rb') as f:
        saved = pickle.load(f)
    args = argparse.Namespace(**saved['args'])
    assert args.target==target, 'inference.pkl is for target '+args.target+', the folder name says '+target
    trained = (args.target_type, args.V, args.D)
    args.logger = Logger(str(run_dir), 'log_inference.txt')
    args.logger.write('\nInference of '+str(run_dir))
    args.device = device
    dataset = get_dataset(args, cache)
    assert dataset.args.target_type==trained[0] and same_norm(dataset.norm, saved['norm']), \
        'data/processed/chronicle.pkl differs from the one of this run (inference.pkl): preprocessed again?'
    args.target_type, args.V, args.D = trained

    model = Strats(args)
    model.load_state_dict(torch.load(run_dir/'checkpoint_best.bin', map_location=device))
    model.to(device)
    evaluator = SurvivalEvaluator(args, saved.get('label_scaler'))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, all_days in [(DRAWS_NAME, False), (ALL_DAYS_NAME, True)]:
            res = evaluator.evaluate(model, dataset, 'test', train_step=None, all_days=all_days,
                                     save_path=str(tmp/name), save_raw_path=str(tmp/raw_name(name)))
            if (run_dir/name).is_file():
                check_reproduced(run_dir/name, tmp/name)
            else:
                args.logger.write('WARNING: no '+name+' in the run folder to compare with')
            shutil.copyfile(tmp/raw_name(name), run_dir/raw_name(name))
            args.logger.write('Test res'+(' (all days)' if all_days else '')+': '+str(res)
                              +', written: '+str(run_dir/raw_name(name)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default='../outputs/chronicle')
    parser.add_argument('--run_dir', type=str, default=None, help='only this run folder (instead of results_dir)')
    parser.add_argument('--targets', type=str, nargs='+', default=None, help='only these targets of results_dir')
    cli = parser.parse_args()
    if cli.run_dir is not None:
        if cli.targets is not None:
            parser.error('--targets only applies to --results_dir, not to --run_dir')
        run_dir = Path(cli.run_dir)
        match = RUN_DIR_PATTERN.search(run_dir.name)
        if match is None or not run_dir.is_dir():
            parser.error('Not a run folder of main.py --dataset chronicle: '+cli.run_dir)
        runs = [(match['target'], run_dir)]
    else:
        if not Path(cli.results_dir).is_dir():
            parser.error('--results_dir '+cli.results_dir+' does not exist')
        runs = [(target, run_dir) for target, _, run_dir in find_runs(Path(cli.results_dir))
                if cli.targets is None or target in cli.targets]
        if not runs:
            parser.error('No run folders'+(' of these targets' if cli.targets else '')+' in '+cli.results_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache, done, skipped, failed = {}, [], [], []
    for target, run_dir in runs:
        reason = unusable(run_dir)
        if reason is not None:
            print('WARNING: skipping '+run_dir.name+': '+reason)
            skipped.append(run_dir.name)
            continue
        try:
            infer(target, run_dir, device, cache)
            done.append(run_dir.name)
        except Exception:
            print('ERROR: inference of '+run_dir.name+' failed:\n'+traceback.format_exc())
            failed.append(run_dir.name)
    print('\nDone: '+str(len(done))+' '+str(done)+'\nSkipped: '+str(skipped)+'\nFailed: '+str(failed))
    if failed:
        sys.exit(1)


if __name__=='__main__':
    main()
