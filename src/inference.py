"""Inference only: adds the raw test predictions to finished run folders of main.py --dataset chronicle.

Settings in configs/inference.yaml (which runs, data, where to write). For every run the best checkpoint is
evaluated on the test split exactly as at the end of main.py: the model (checkpoint_best.bin) and everything else
(hyperparameters, target, seed and num_eval_draws of the test days, normalization, label scaler) come from the run
folder (inference.pkl), the data from data_path. Written (into the run folder, or <output_dir>/<run folder name>/):

    predictions_test_raw.csv             (same rows as predictions_test.csv)
    predictions_test_all_days_raw.csv    (same rows as predictions_test_all_days.csv)
    log_inference.txt

in the units of the model output instead of mapped back with the label scaler (evaluator_survival.py). Nothing else
is changed. Each existing predictions file of the run must be reproduced, otherwise the raw file is not written and
the run is reported as failed (e.g. data_path is not the data the run was trained on).

    cd src && python inference.py --config ../configs/inference.yaml
On the cluster: sbatch scripts/inference.sbatch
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
import yaml

from ablation import same_norm, unusable
from dataset_chronicle import ChronicleDataset
from evaluator_survival import SurvivalEvaluator
from modeling_strats import Strats
from overall_evaluation import ALL_DAYS_NAME, DRAWS_NAME, RUN_DIR_PATTERN, find_runs
from utils import Logger

KEYS = ['results_dir', 'run_dirs', 'targets', 'data_path', 'output_dir', 'eval_batch_size']


def load_config(path):
    """The config, checked: every key present, no unknown key, every value of the right type."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    def fail(message):
        raise SystemExit('Error in '+path+': '+message)
    if not isinstance(cfg, dict):
        fail('not a YAML mapping')
    missing, unknown = [k for k in KEYS if k not in cfg], [k for k in cfg if k not in KEYS]
    if missing or unknown:
        fail('missing keys '+str(missing)+', unknown keys '+str(unknown)+' (expected '+str(KEYS)+')')
    def is_list_of_str(x):
        return isinstance(x, list) and len(x)>0 and all(isinstance(t, str) and t for t in x) and len(set(x))==len(x)
    if cfg['run_dirs'] is not None and not is_list_of_str(cfg['run_dirs']):
        fail('run_dirs must be null or a non-empty list of distinct run folders')
    if cfg['targets']!='all' and not is_list_of_str(cfg['targets']):
        fail('targets must be "all" or a non-empty list of distinct target names')
    if cfg['run_dirs'] is not None and cfg['targets']!='all':
        fail('targets selects runs of results_dir: with run_dirs, set targets: all')
    for k in ['results_dir', 'data_path']:
        if not (isinstance(cfg[k], str) and cfg[k]):
            fail(k+' must be a path')
    if cfg['output_dir'] is not None and not (isinstance(cfg['output_dir'], str) and cfg['output_dir']):
        fail('output_dir must be null or a path')
    if not (isinstance(cfg['eval_batch_size'], int) and not isinstance(cfg['eval_batch_size'], bool)
            and cfg['eval_batch_size']>=1):
        fail('eval_batch_size must be an integer >= 1')
    if not Path(cfg['data_path']).is_file():
        fail('data_path '+cfg['data_path']+' does not exist')
    return cfg


def select_runs(cfg):
    """(target, run folder) of every run of the config."""
    if cfg['run_dirs'] is not None:
        runs = []
        for run_dir in cfg['run_dirs']:
            run_dir = Path(run_dir.rstrip('/'))
            match = RUN_DIR_PATTERN.search(run_dir.name)
            if match is None or not run_dir.is_dir():
                raise SystemExit('Not a run folder of main.py --dataset chronicle: '+str(run_dir))
            runs.append((match['target'], run_dir))
        return runs
    if not Path(cfg['results_dir']).is_dir():
        raise SystemExit('results_dir '+cfg['results_dir']+' does not exist')
    runs = [(target, run_dir) for target, _, run_dir in find_runs(Path(cfg['results_dir']))
            if cfg['targets']=='all' or target in cfg['targets']]
    if not runs:
        raise SystemExit('No run folders'+(' of '+str(cfg['targets']) if cfg['targets']!='all' else '')
                         +' in '+cfg['results_dir'])
    return runs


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
    key = (args.data_path, args.target, args.train_frac, args.seed, args.num_eval_draws, args.max_obs)
    if cache.get('key')!=key:
        cache.clear() # free the previous one first
        cache.update(dataset=ChronicleDataset(args), key=key)
    return cache['dataset']


def infer(cfg, target, run_dir, device, cache):
    with open(run_dir/'inference.pkl', 'rb') as f:
        saved = pickle.load(f)
    args = argparse.Namespace(**saved['args'])
    assert args.target==target, 'inference.pkl is for target '+args.target+', the folder name says '+target
    trained = (args.target_type, args.V, args.D)
    out_dir = run_dir if cfg['output_dir'] is None else Path(cfg['output_dir'])/run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    args.logger = Logger(str(out_dir), 'log_inference.txt')
    args.logger.write('\nInference of '+str(run_dir)+'\n'+str(cfg))
    args.device, args.data_path, args.eval_batch_size = device, cfg['data_path'], cfg['eval_batch_size']
    dataset = get_dataset(args, cache)
    assert dataset.args.target_type==trained[0] and same_norm(dataset.norm, saved['norm']), \
        cfg['data_path']+' is not the data of this run (normalization differs from inference.pkl)'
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
            shutil.copyfile(tmp/raw_name(name), out_dir/raw_name(name))
            args.logger.write('Test res'+(' (all days)' if all_days else '')+': '+str(res)
                              +', written: '+str(out_dir/raw_name(name)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='../configs/inference.yaml')
    cfg = load_config(parser.parse_args().config)
    runs = select_runs(cfg)
    print('Runs: '+str([run_dir.name for _, run_dir in runs]))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache, done, skipped, failed = {}, [], [], []
    for target, run_dir in runs:
        reason = unusable(run_dir)
        if reason is not None:
            print('WARNING: skipping '+run_dir.name+': '+reason)
            skipped.append(run_dir.name)
            continue
        try:
            infer(cfg, target, run_dir, device, cache)
            done.append(run_dir.name)
        except Exception:
            print('ERROR: inference of '+run_dir.name+' failed:\n'+traceback.format_exc())
            failed.append(run_dir.name)
    print('\nDone: '+str(len(done))+' '+str(done)+'\nSkipped: '+str(skipped)+'\nFailed: '+str(failed))
    if failed:
        sys.exit(1)


if __name__=='__main__':
    main()
