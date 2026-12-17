"""Patient ablation of STraTS on the Chronicle cohort: STraTS is trained on the data of the normal STraTS runs
(data_path, the pickle of preprocess_chronicle.py) with only the train patients of each fraction of Chronicle's patient
ablation, so that STraTS and Chronicle are trained on the same patients at every fraction. One command, from the repo
root:

    bash scripts/patient_ablation.sbatch           # checks the inputs, then submits the data preparation (one CPU
                                                   # job per fraction) and the training (one GPU job per fraction x
                                                   # target x run, starts when the preparation has succeeded)
    bash scripts/patient_ablation.sbatch --list    # checks the inputs and lists the training runs, submits nothing

Settings in configs/patient_ablation.yaml (relative paths relative to src/). Used by the scripts, from src/:

    python patient_ablation.py --config ../configs/patient_ablation.yaml --check        # check the inputs
    python patient_ablation.py --config ../configs/patient_ablation.yaml --count        # "<#fractions> <#runs> <max_parallel>"
    python patient_ablation.py --config ../configs/patient_ablation.yaml --list         # the training runs
    python patient_ablation.py --config ../configs/patient_ablation.yaml --prepare <i>  # data of fraction i
    python patient_ablation.py --config ../configs/patient_ablation.yaml --task <i>     # train run i

Data. data_path is the pickle the normal STraTS runs were trained on (default ../data/processed/chronicle.pkl): its
observations, targets, val and test patients are used unchanged, and so are its label scalers
(<data_path without .pkl>_label_scalers.pkl, to save regression predictions in the original units). Only the train
patients change: patient_lists is the folder of Chronicle's patient ablation with one folder ablation_<f> per fraction
f and in it (splits/ or directly) train_patients.csv, val_patients.csv and test_patients.csv (column patient_id, or the
only column "0" as older versions of Chronicle's make_datasets.py wrote them). Nothing is drawn here. The train
patients of fraction f are those of Chronicle's train_patients.csv. Folders ablation_missing_* (Chronicle's data
ablation) are not fractions and are ignored. Everything else (normalization statistics of STraTS, the vocabulary,
max_day) is computed by main.py from the train patients of the fraction, as in the normal run from all train patients.

Checked before anything is submitted (--check): data_path and its target list exist, every fraction has its patient
lists, Chronicle's val and test patients are the same in every fraction, no train patient is a val or test patient.
Checked in the preparation of each fraction (against the pickle; a failure stops the training): Chronicle's val and test
patients are exactly the val and test patients of the pickle, and every train patient of the fraction is a train
patient of the pickle. A patient of Chronicle's lists who is not in the pickle at all (preprocess_chronicle.py drops a
patient without any feature of the schema) is the only allowed difference; their number is printed and saved. As in
the normal training, main.py then drops per target the patients without a time-series observation or without a day
with a target (counted in its log.txt).

Prepared data in data_dir: ablation_<f>.pkl (= data_path with only the train patients of the fraction; the rows of the
other train patients removed), ablation_<f>_label_scalers.pkl (a copy of those of data_path), ablation_<f>_targets.txt
and ablation_<f>_source.json (the files it was made from: path, size, modification time; written last). A fraction is
prepared again only if one of these files changed.

Training: every fraction x target x run is one run of main.py --dataset chronicle --data_path <data_dir>/ablation_<f>.pkl
with the hyperparameters of the config, run tag <r>o<num_runs> (seed = seed + r), as train_chronicle.py does for the
normal runs, and --eval_cuts_from data_path: the val / test days (num_eval_draws random days per patient) are those of
the normal run, not drawn anew (they would depend on the train patients; see dataset_chronicle.py). Output: ../outputs/chronicle/patient_ablation/ablation_<f>/<run folder, named as in outputs/chronicle>/
(log.txt, checkpoint_best.bin, inference.pkl, predictions_test*.csv, data_source.json = the _source.json of the data it
was trained on). A run is skipped only if it has finished ("Test res of the best checkpoint" in its log.txt) on exactly
the current data with exactly the current main.py arguments (its data_source.json), unless overwrite: true; otherwise its log.txt is started anew. Fraction 1.0 =
the normal training runs in outputs/chronicle.
"""
import argparse
import json
import os
import pickle
import re
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from preprocess_chronicle import cohort_targets
from train_chronicle import is_int, main_args

SRC = Path(__file__).resolve().parent
KEYS = ['data_path', 'patient_lists', 'fractions', 'data_dir', 'targets', 'num_runs', 'runs', 'max_parallel',
        'overwrite', 'hyperparameters']
# set by this script, not in hyperparameters
RESERVED = ['dataset', 'target', 'run', 'train_frac', 'output_dir', 'output_dir_prefix', 'data_path', 'eval_cuts_from']
SPLITS = ['train', 'val', 'test']
FRACTION_DIR = re.compile(r'^ablation_(?P<fraction>[0-9]+(?:\.[0-9]+)?)$')
OUTPUT_PREFIX = 'patient_ablation/' # main.py writes to ../outputs/chronicle/<OUTPUT_PREFIX>ablation_<f>/<run folder>
FINISHED = 'Test res of the best checkpoint' # written by main.py after the final test evaluation
RUN_SOURCE_NAME = 'data_source.json'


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
    if cfg['patient_lists'] is None:
        fail('patient_lists is not set: enter the folder of Chronicle\'s current patient ablation (one folder '
             'ablation_<f> per fraction with train_patients.csv, val_patients.csv, test_patients.csv), the one '
             'Chronicle\'s ablation runs were trained with. There is deliberately no default, so that no old '
             'patient lists are used.')
    for k in ['data_path', 'patient_lists', 'data_dir']:
        if not (isinstance(cfg[k], str) and cfg[k]):
            fail(k+' must be a path')
    if not cfg['data_path'].endswith('.pkl'):
        fail('data_path must be the .pkl of preprocess_chronicle.py')
    fractions = cfg['fractions']
    if fractions is not None:
        if not (isinstance(fractions, list) and len(fractions)>0
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0<x<1 for x in fractions)):
            fail('fractions must be null (every fraction of patient_lists) or a non-empty list of numbers between 0 '
                 'and 1, e.g. [0.1, 0.5]')
        if len({Fraction(str(x)) for x in fractions})<len(fractions):
            fail('fractions contains a fraction more than once')
    targets = cfg['targets']
    if targets!='all' and not (isinstance(targets, list) and len(targets)>0
                               and all(isinstance(t, str) and t for t in targets) and len(set(targets))==len(targets)):
        fail('targets must be "all" or a non-empty list of distinct target names')
    if not (is_int(cfg['num_runs']) and cfg['num_runs']>=1):
        fail('num_runs must be an integer >= 1')
    runs = cfg['runs']
    if runs is not None and not (isinstance(runs, list) and len(runs)>0 and all(is_int(r) for r in runs)
                                 and len(set(runs))==len(runs) and all(1<=r<=cfg['num_runs'] for r in runs)):
        fail('runs must be null or a non-empty list of distinct integers from 1 to num_runs')
    if not (is_int(cfg['max_parallel']) and cfg['max_parallel']>=1):
        fail('max_parallel must be an integer >= 1')
    if not isinstance(cfg['overwrite'], bool):
        fail('overwrite must be true or false')
    hyper = cfg['hyperparameters'] or {}
    if not isinstance(hyper, dict):
        fail('hyperparameters must be a mapping (main.py argument -> value)')
    for k, v in hyper.items():
        if k in RESERVED:
            fail('hyperparameters: '+str(k)+' is set by patient_ablation.py, not in the config')
        if not (isinstance(k, str) and (v is None or isinstance(v, str)
                                        or (isinstance(v, (int, float)) and not isinstance(v, bool)))):
            fail('hyperparameters: '+str(k)+': '+repr(v)+' (a main.py argument needs a number or a string)')
    cfg['hyperparameters'] = hyper
    return cfg


def as_ids(values):
    """Patient ids as a set, comparable between Chronicle's patient lists and the pickle: integers if every id is a
    whole number (Chronicle may write them as floats), else strings."""
    s = pd.Series(list(values))
    num = pd.to_numeric(s, errors='coerce')
    if len(s)>0 and num.notna().all() and (num==num.round()).all():
        return set(num.astype('int64').tolist())
    return set(s.astype(str).tolist())


def list_path(folder, split):
    """Chronicle's patient list of a split: splits/<split>_patients.csv or <split>_patients.csv."""
    for path in [folder/'splits'/(split+'_patients.csv'), folder/(split+'_patients.csv')]:
        if path.is_file():
            return path
    raise SystemExit('No '+split+'_patients.csv (or splits/'+split+'_patients.csv) in '+str(folder))


def patient_list(folder, split):
    """The patients of a split as Chronicle wrote them: column patient_id, or (older versions of Chronicle's
    make_datasets.py, an unnamed pandas Series) the only column, named "0"."""
    path = list_path(folder, split)
    df = pd.read_csv(path)
    if 'patient_id' in df.columns:
        ids = df['patient_id']
    elif list(df.columns)==['0']:
        ids = df['0']
    else:
        raise SystemExit(str(path)+': expected a column patient_id (or only the column "0" of an unnamed pandas '
                         'Series), found '+str(list(df.columns)))
    if ids.isna().any() or ids.duplicated().any():
        raise SystemExit(str(path)+': missing or duplicate patient ids')
    return as_ids(ids)


def get_fractions(cfg):
    """[(name, folder)] of the fractions of the config, sorted by fraction: every folder ablation_<f> of
    patient_lists (fractions: null) or those of the list."""
    root = Path(cfg['patient_lists'])
    if not root.is_dir():
        raise SystemExit('patient_lists '+str(root)+' does not exist')
    found = {}
    for folder in sorted(root.iterdir()):
        match = FRACTION_DIR.match(folder.name)
        if match and folder.is_dir():
            fraction = Fraction(match['fraction'])
            if fraction in found:
                raise SystemExit('Two folders for fraction '+match['fraction']+': '+found[fraction].name+', '+folder.name)
            if not 0<fraction<1:
                raise SystemExit(str(folder)+': fraction not between 0 and 1')
            found[fraction] = folder
    if not found:
        raise SystemExit('No folder ablation_<fraction> in patient_lists '+str(root)+' (written by Chronicle: '
                         'python -m analysis.ablation.make_datasets --mode patient)')
    if cfg['fractions'] is None:
        wanted = sorted(found)
    else:
        wanted = sorted(Fraction(str(x)) for x in cfg['fractions'])
        if missing := [w for w in wanted if w not in found]:
            raise SystemExit('fractions '+str([float(w) for w in missing])+' are not in patient_lists '+str(root)
                             +', which has '+str([found[f].name for f in sorted(found)]))
    return [(found[f].name, found[f]) for f in wanted]


def check_inputs(cfg, fractions, verbose):
    """Checks the inputs that can be checked without loading the pickle (see the header); returns the targets."""
    if not Path(cfg['data_path']).is_file():
        raise SystemExit('data_path '+cfg['data_path']+' does not exist (the pickle of the normal STraTS runs, '
                         'scripts/preprocess_chronicle.sbatch)')
    targets = cohort_targets(cfg['data_path'])
    rows, ref = [], None
    for name, folder in fractions:
        def fail(message):
            raise SystemExit(str(folder)+': '+message)
        lists = {s:patient_list(folder, s) for s in SPLITS}
        if not lists['train']:
            fail('no train patients')
        if (lists['train']&(lists['val']|lists['test'])) or (lists['val']&lists['test']):
            fail('a patient is in more than one split')
        if ref is None:
            ref = {'name':name, 'val':lists['val'], 'test':lists['test']}
        else:
            for s in ['val', 'test']:
                if lists[s]!=ref[s]:
                    fail('its '+s+' patients differ from those of '+ref['name']+' (every fraction must have the same '
                         'val and test patients)')
        rows.append({'fraction':name, **{s+'_patients':len(lists[s]) for s in SPLITS}})
    if verbose:
        print('Data (as the normal STraTS runs): '+str(Path(cfg['data_path']).resolve()))
        print('Train patients per fraction: Chronicle\'s patient lists in '+str(Path(cfg['patient_lists']).resolve()))
        print(pd.DataFrame(rows).to_string(index=False))
        print('Checked: val and test patients identical in every fraction, splits disjoint. Checked against the data '
              'in the preparation job: val / test = those of the data, every train patient a train patient of the data.')
        print('Targets of the data: '+str(targets))
    return targets


def get_tasks(cfg, verbose=False):
    """(fraction name, fraction folder, target, run) of every training run, in task order."""
    fractions = get_fractions(cfg)
    data_targets = check_inputs(cfg, fractions, verbose)
    if cfg['targets']=='all':
        targets = data_targets
    else:
        if unknown := [t for t in cfg['targets'] if t not in data_targets]:
            raise SystemExit('Targets not in the data: '+str(unknown)+'. Targets: '+str(data_targets))
        targets = cfg['targets']
    runs = cfg['runs'] if cfg['runs'] is not None else list(range(1, cfg['num_runs']+1))
    return fractions, [(name, folder, target, run) for name, folder in fractions for target in targets for run in runs]


def with_suffix(pkl, suffix):
    """<pkl without .pkl><suffix>, as preprocess_chronicle.py / main.py name the files next to a pickle."""
    return os.path.splitext(pkl)[0]+suffix


def data_paths(cfg, name):
    """The files of the prepared fraction."""
    pkl = os.path.join(cfg['data_dir'], name+'.pkl')
    return {'pkl':pkl, 'label_scalers':with_suffix(pkl, '_label_scalers.pkl'), 'targets':with_suffix(pkl, '_targets.txt'),
            'source':with_suffix(pkl, '_source.json')}


def source_files(cfg, folder):
    """Every input of the preparation of a fraction: path, size and modification time."""
    paths = [Path(cfg['data_path']), Path(with_suffix(cfg['data_path'], '_label_scalers.pkl')),
             Path(with_suffix(cfg['data_path'], '_targets.txt'))]+[list_path(folder, s) for s in SPLITS]
    out = []
    for p in paths:
        p = p.resolve()
        if p.is_file():
            st = p.stat()
            out.append({'path':str(p), 'size':st.st_size, 'mtime_ns':st.st_mtime_ns})
        else:
            out.append({'path':str(p), 'missing':True})
    return out


def current_source(cfg, name, folder):
    """The _source.json of the prepared fraction if it was prepared from the current files, else None."""
    paths = data_paths(cfg, name)
    if not (os.path.isfile(paths['pkl']) and os.path.isfile(paths['source'])):
        return None
    with open(paths['source']) as f:
        source = json.load(f)
    return source if source.get('source')==source_files(cfg, folder) else None


def write_json(obj, path):
    """Atomically."""
    tmp = str(path)+'.tmp'+str(os.getpid())
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def copy_atomic(src, dst):
    tmp = dst+'.tmp'+str(os.getpid())
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def prepare(cfg, name, folder):
    """The data of one fraction: data_path with only the train patients of the fraction (see the header)."""
    paths = data_paths(cfg, name)
    if current_source(cfg, name, folder) is not None:
        print(name+': already prepared from the current files, nothing to do ('+paths['pkl']+')')
        return
    os.makedirs(cfg['data_dir'], exist_ok=True)
    if os.path.exists(paths['source']): # no valid marker while the files are replaced
        os.remove(paths['source'])
    source = source_files(cfg, folder)

    with open(cfg['data_path'], 'rb') as f:
        data, oc, train_ids, val_ids, test_ids = pickle.load(f)
    full = {'train':as_ids(train_ids), 'val':as_ids(val_ids), 'test':as_ids(test_ids)}
    in_data = full['train']|full['val']|full['test']
    lists = {s:patient_list(folder, s) for s in SPLITS}
    patients = {}
    for s in SPLITS:
        # a patient of Chronicle's list must be in the same split of the data, or not in the data at all
        if wrong := (lists[s]&in_data)-full[s]:
            raise SystemExit(name+': '+str(len(wrong))+' of Chronicle\'s '+s+' patients are in another split of '
                             +cfg['data_path']+', e.g. '+str(sorted(wrong, key=str)[:5]))
        patients[s] = {'chronicle':len(lists[s]), 'in_data':len(lists[s]&in_data),
                       'not_in_data':len(lists[s]-in_data)}
    for s in ['val', 'test']:
        if extra := full[s]-lists[s]:
            raise SystemExit(name+': '+str(len(extra))+' '+s+' patients of '+cfg['data_path']+' are not in Chronicle\'s '
                             +s+' patients of '+str(folder)+', e.g. '+str(sorted(extra, key=str)[:5]))
    print(name+': patients per split (Chronicle\'s list, of them in the data, not in the data): '+str(patients), flush=True)

    keep_train = lists['train']&full['train']
    train_ids = np.asarray(train_ids)
    train_new = train_ids[np.array([as_ids([i]).pop() in keep_train for i in train_ids], dtype=bool)] # order, dtype kept
    assert len(train_new)==len(keep_train)
    keep = as_ids(train_new)|full['val']|full['test']
    def subset(df):
        ids = df['ts_id']
        return df.loc[ids.map(lambda i:as_ids([i]).pop() in keep) if ids.dtype==object else ids.isin(list(keep))]
    data, oc = subset(data), subset(oc)
    print(name+': '+str(len(train_new))+' of '+str(len(train_ids))+' train patients of the data, '+str(len(val_ids))
          +' val, '+str(len(test_ids))+' test; '+str(len(data))+' observations', flush=True)

    tmp = paths['pkl']+'.tmp'+str(os.getpid())
    with open(tmp, 'wb') as f:
        pickle.dump([data, oc, train_new, val_ids, test_ids], f)
    os.replace(tmp, paths['pkl'])
    for key, suffix in [('label_scalers', '_label_scalers.pkl'), ('targets', '_targets.txt')]:
        src = with_suffix(cfg['data_path'], suffix)
        if os.path.isfile(src):
            copy_atomic(src, paths[key])
        elif os.path.exists(paths[key]): # no stale copy
            os.remove(paths[key])
    if source_files(cfg, folder)!=source:
        raise SystemExit(name+': the input files changed during the preparation, run it again')
    write_json({'data_path':str(Path(cfg['data_path']).resolve()), 'patient_lists':str(folder.resolve()),
                'source':source, 'patients':patients, 'train_patients_used':len(train_new)}, paths['source'])
    print(name+': saved '+paths['pkl'])


def task_argv(cfg, name, target, run):
    """Arguments of main.py for one training run: those of train_chronicle.py, plus the data and output folder."""
    return main_args(cfg, target, run)+['--data_path', data_paths(cfg, name)['pkl'], '--eval_cuts_from', cfg['data_path'],
                                        '--output_dir_prefix', OUTPUT_PREFIX+name+'/']


def run_folder(argv):
    """The output folder main.py uses with these arguments (main.py's own naming, so it is exactly the same)."""
    import main # torch, transformers: only in the training job
    saved = sys.argv
    sys.argv = ['main.py']+argv
    try:
        args = main.parse_args()
    finally:
        sys.argv = saved
    main.set_output_dir(args)
    return Path(args.output_dir)


def check_array(args, n, what):
    if args.array_min is not None or args.array_max is not None:
        if (args.array_min, args.array_max)!=(0, n-1):
            raise SystemExit('The SLURM array is '+str(args.array_min)+'-'+str(args.array_max)+', but the config has '
                             +str(n)+' '+what+' (array 0-'+str(n-1)+'). Submit with "bash scripts/patient_ablation.sbatch", '
                             'which sets the arrays.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='../configs/patient_ablation.yaml')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='check the inputs and print the fractions')
    mode.add_argument('--count', action='store_true', help='print "<#fractions> <#training runs> <max_parallel>"')
    mode.add_argument('--list', action='store_true', help='check the inputs and print the training runs')
    mode.add_argument('--prepare', type=int, default=None, help='prepare the data of this fraction (SLURM array task id)')
    mode.add_argument('--task', type=int, default=None, help='run this training run (SLURM array task id)')
    # bounds of the SLURM array: must be exactly 0 to n-1, so that nothing is left out or run twice
    parser.add_argument('--array_min', type=int, default=None)
    parser.add_argument('--array_max', type=int, default=None)
    args = parser.parse_args()

    config = os.path.abspath(args.config)
    os.chdir(SRC) # relative paths of the config (and of main.py) are relative to src/
    cfg = load_config(config)
    fractions, tasks = get_tasks(cfg, verbose=args.check or args.list)

    if args.check:
        return
    if args.count:
        print(len(fractions), len(tasks), min(cfg['max_parallel'], len(tasks)))
        return
    if args.list:
        print('\nTraining runs (output: ../outputs/chronicle/'+OUTPUT_PREFIX+'<fraction>/<run folder>/):')
        for i, (name, _, target, run) in enumerate(tasks):
            print(i, name, 'python main.py '+' '.join(task_argv(cfg, name, target, run)))
        return

    if args.prepare is not None:
        check_array(args, len(fractions), 'fractions')
        if not 0<=args.prepare<len(fractions):
            raise SystemExit('Fraction '+str(args.prepare)+' out of range: the config has '+str(len(fractions)))
        name, folder = fractions[args.prepare]
        print('Preparing '+str(args.prepare)+' of '+str(len(fractions))+': '+name+' (train patients from '+str(folder)
              +', data '+cfg['data_path']+')', flush=True)
        prepare(cfg, name, folder)
        return

    if args.task is None:
        if len(tasks)!=1:
            raise SystemExit(config+' has '+str(len(tasks))+' training runs: submit everything with '
                             '"bash scripts/patient_ablation.sbatch" (not sbatch)')
        task = 0
    else:
        task = args.task
        check_array(args, len(tasks), 'training runs')
        if not 0<=task<len(tasks):
            raise SystemExit('Task '+str(task)+' out of range: the config has '+str(len(tasks))+' training runs')
    name, folder, target, run = tasks[task]
    print('Task '+str(task)+' of '+str(len(tasks))+': '+name+', target '+target+', run '+str(run)+'o'
          +str(cfg['num_runs']), flush=True)
    source = current_source(cfg, name, folder)
    if source is None:
        raise SystemExit(name+' is not prepared from the current files ('+data_paths(cfg, name)['pkl']+'): submit with '
                         '"bash scripts/patient_ablation.sbatch", which prepares the data first')
    argv = task_argv(cfg, name, target, run)
    out = run_folder(argv)
    log, run_source = out/'log.txt', out/RUN_SOURCE_NAME
    finished = log.is_file() and FINISHED in log.read_text(errors='replace')
    marker = {'data':source, 'main_args':argv} # the data and the exact arguments the run is trained with
    same_data = run_source.is_file() and json.loads(run_source.read_text())==marker
    if finished and same_data and not cfg['overwrite']:
        print('Already finished on the current data, skipped (overwrite: false): '+str(out))
        return
    # a new run: a fresh log (an old one, e.g. of other data, must not count as finished), then the data it uses
    for path in [log, run_source]:
        if path.exists():
            path.unlink()
    write_json(marker, run_source)
    print('python main.py '+' '.join(argv), flush=True)
    os.execv(sys.executable, [sys.executable, 'main.py']+argv)


if __name__=='__main__':
    main()
