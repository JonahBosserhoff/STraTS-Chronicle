"""Patient ablation of STraTS on the Chronicle cohort: STraTS is trained on every dataset of Chronicle's patient
ablation (Chronicle: python -m analysis.ablation.make_datasets --mode patient), so that STraTS and Chronicle see
exactly the same patients at every fraction. One command, from the repo root:

    bash scripts/patient_ablation.sbatch           # checks the inputs, then submits the preprocessing (one CPU job
                                                   # per fraction) and the training (one GPU job per fraction x
                                                   # target x run, starts when the preprocessing has succeeded)
    bash scripts/patient_ablation.sbatch --list    # checks the inputs and lists the training runs, submits nothing

Settings in configs/patient_ablation.yaml (relative paths relative to src/). Used by the scripts, from src/:

    python patient_ablation.py --config ../configs/patient_ablation.yaml --check        # check the inputs
    python patient_ablation.py --config ../configs/patient_ablation.yaml --count        # "<#fractions> <#runs> <max_parallel>"
    python patient_ablation.py --config ../configs/patient_ablation.yaml --list         # the training runs
    python patient_ablation.py --config ../configs/patient_ablation.yaml --prepare <i>  # preprocess fraction i
    python patient_ablation.py --config ../configs/patient_ablation.yaml --task <i>     # train run i

Data. chronicle_ablation_data is Chronicle's ablation_data folder: one folder ablation_<f> per fraction f with
ablation_<f>_{train,val,test}.csv (a random f of Chronicle's train patients, Chronicle's val and test patients, scaled
with scalers fitted on these train patients, as Chronicle was trained on them) and splits/{train,val,test}_patients.csv.
STraTS reads these very CSVs (preprocess_chronicle.py, as for the full cohort), so the train, val and test patients
and the scaling of every fraction are those of Chronicle's run of that fraction; nothing is drawn here. Folders
ablation_missing_* (Chronicle's data ablation) are not fractions and are ignored.

Checked before anything is submitted (--check): every fraction has its three CSVs and patient lists, val and test are
the same patients in every fraction, no train patient is a val or test patient, every fraction has the same targets;
with chronicle_cohort, also that val and test are those of the full cohort (a warning otherwise). Checked after the
preprocessing of a fraction: the patients of every split of the pickle are patients of Chronicle's list of that split
(patients whose rows are all outside the global-format schema drop out, as in the full preprocessing; their number is
printed and saved in _source.json). As in the full training, main.py then drops per target the patients without a
time-series observation or without a day with a target (counted in its log.txt).

Preprocessed data in data_dir: ablation_<f>.pkl, ablation_<f>_label_scalers.pkl (Chronicle's label scalers of that
fraction: regression predictions are saved in the original units with them), ablation_<f>_targets.txt and
ablation_<f>_source.json (the Chronicle files it was made from, written last). A fraction is preprocessed again only
if one of its Chronicle files changed (path, size or modification time).

Training: every fraction x target x run is one run of main.py --dataset chronicle --data_path <data_dir>/ablation_<f>.pkl
with the hyperparameters of the config, run tag <r>o<num_runs> (seed = seed + r), as train_chronicle.py does for the
full cohort. Output: ../outputs/chronicle/patient_ablation/ablation_<f>/<run folder, named as in outputs/chronicle>/
(log.txt, checkpoint_best.bin, inference.pkl, predictions_test*.csv). A run already finished ("Test res of the best
checkpoint" in its log.txt) is skipped, unless overwrite: true. Fraction 1.0 = the normal training runs in
outputs/chronicle (the full cohort).
"""
import argparse
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import pandas as pd
import yaml

from preprocess_chronicle import target_columns
from train_chronicle import is_int, main_args

SRC = Path(__file__).resolve().parent
KEYS = ['chronicle_ablation_data', 'global_format', 'chronicle_cohort', 'fractions', 'data_dir', 'targets',
        'num_runs', 'runs', 'max_parallel', 'overwrite', 'hyperparameters']
# set by this script, not in hyperparameters
RESERVED = ['dataset', 'target', 'run', 'train_frac', 'output_dir', 'output_dir_prefix', 'data_path']
SPLITS = ['train', 'val', 'test']
FRACTION_DIR = re.compile(r'^ablation_(?P<fraction>[0-9]+(?:\.[0-9]+)?)$')
OUTPUT_PREFIX = 'patient_ablation/' # main.py writes to ../outputs/chronicle/<OUTPUT_PREFIX>ablation_<f>/<run folder>
FINISHED = 'Test res of the best checkpoint' # written by main.py after the final test evaluation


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
    for k in ['chronicle_ablation_data', 'global_format', 'data_dir']:
        if not (isinstance(cfg[k], str) and cfg[k]):
            fail(k+' must be a path')
    if cfg['chronicle_cohort'] is not None and not (isinstance(cfg['chronicle_cohort'], str) and cfg['chronicle_cohort']):
        fail('chronicle_cohort must be null or a path')
    fractions = cfg['fractions']
    if fractions is not None:
        if not (isinstance(fractions, list) and len(fractions)>0
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0<x<1 for x in fractions)):
            fail('fractions must be null (every fraction of chronicle_ablation_data) or a non-empty list of numbers '
                 'between 0 and 1, e.g. [0.1, 0.5]')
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


def split_csv(fraction_dir, split):
    """The one *_<split>.csv of a fraction folder (the file preprocess_chronicle.py reads)."""
    paths = sorted(fraction_dir.glob('*_'+split+'.csv'))
    if len(paths)!=1:
        raise SystemExit('Expected one *_'+split+'.csv in '+str(fraction_dir)+', found '+str([p.name for p in paths]))
    return paths[0]


def patient_list(folder, split):
    """The patients of a split as Chronicle wrote them: splits/<split>_patients.csv (or <split>_patients.csv), with the
    column patient_id, or (older versions of Chronicle's make_datasets.py, an unnamed pandas Series) the only column,
    named "0"."""
    for path in [folder/'splits'/(split+'_patients.csv'), folder/(split+'_patients.csv')]:
        if path.is_file():
            df = pd.read_csv(path)
            if 'patient_id' in df.columns:
                ids = df['patient_id']
            elif list(df.columns)==['0']:
                ids = df['0']
            else:
                raise SystemExit(str(path)+': expected a column patient_id (or only the column "0" of an unnamed '
                                 'pandas Series), found '+str(list(df.columns)))
            if ids.isna().any() or ids.duplicated().any():
                raise SystemExit(str(path)+': missing or duplicate patient ids')
            return as_ids(ids)
    raise SystemExit('No splits/'+split+'_patients.csv in '+str(folder))


def get_fractions(cfg):
    """[(name, folder)] of the fractions of the config, sorted by fraction: every folder ablation_<f> of
    chronicle_ablation_data (fractions: null) or those of the list."""
    root = Path(cfg['chronicle_ablation_data'])
    if not root.is_dir():
        raise SystemExit('chronicle_ablation_data '+str(root)+' does not exist')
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
        raise SystemExit('No folder ablation_<fraction> in chronicle_ablation_data '+str(root)+' (written by '
                         'Chronicle: python -m analysis.ablation.make_datasets --mode patient)')
    if cfg['fractions'] is None:
        wanted = sorted(found)
    else:
        wanted = sorted(Fraction(str(x)) for x in cfg['fractions'])
        if missing := [w for w in wanted if w not in found]:
            raise SystemExit('fractions '+str([float(w) for w in missing])+' are not in chronicle_ablation_data '
                             +str(root)+', which has '+str([found[f].name for f in sorted(found)]))
    return [(found[f].name, found[f]) for f in wanted]


def check_inputs(cfg, fractions, verbose):
    """Checks Chronicle's ablation datasets (see the header) and returns the targets of the cohort."""
    if not Path(cfg['global_format']).is_file():
        raise SystemExit('global_format '+cfg['global_format']+' does not exist')
    rows, ref = [], None
    for name, folder in fractions:
        def fail(message):
            raise SystemExit(str(folder)+': '+message)
        lists = {s:patient_list(folder, s) for s in SPLITS}
        targets = None
        for s in SPLITS:
            columns = pd.read_csv(split_csv(folder, s), nrows=0).columns
            t = list(target_columns(columns))
            if targets is None:
                targets = t
            elif t!=targets:
                fail('the targets of its *_'+s+'.csv differ from those of its *_train.csv')
        if not targets:
            fail('no targets (<T>_TIME / <T>_EVENT or label_* columns)')
        if not lists['train']:
            fail('no train patients')
        if (lists['train']&(lists['val']|lists['test'])) or (lists['val']&lists['test']):
            fail('a patient is in more than one split')
        if ref is None:
            ref = {'name':name, 'val':lists['val'], 'test':lists['test'], 'targets':targets}
        else:
            for s in ['val', 'test']:
                if lists[s]!=ref[s]:
                    fail('its '+s+' patients differ from those of '+ref['name']+' (every fraction must have the same '
                         'val and test patients)')
            if targets!=ref['targets']:
                fail('its targets differ from those of '+ref['name'])
        rows.append({'fraction':name, **{s+'_patients':len(lists[s]) for s in SPLITS}})
    warnings = []
    if cfg['chronicle_cohort'] is not None:
        cohort = Path(cfg['chronicle_cohort'])
        full = {s:patient_list(cohort, s) for s in SPLITS}
        for s in ['val', 'test']:
            if full[s]!=ref[s]:
                warnings.append('WARNING: the '+s+' patients of the ablation datasets differ from those of '
                                'chronicle_cohort '+str(cohort)+' ('+str(len(ref[s]-full[s]))+' not in it, '
                                +str(len(full[s]-ref[s]))+' missing)')
        for row, (name, folder) in zip(rows, fractions):
            row['train_in_full_train'] = len(patient_list(folder, 'train')&full['train'])
        rows.append({'fraction':'full ('+cohort.name+')', **{s+'_patients':len(full[s]) for s in SPLITS}})
    if verbose:
        print('Chronicle\'s patient ablation: '+str(cfg['chronicle_ablation_data']))
        print(pd.DataFrame(rows).to_string(index=False))
        print('Checked: val and test patients identical in every fraction, splits disjoint, same targets: '
              +str(ref['targets']))
        for w in warnings:
            print(w)
    return ref['targets']


def get_tasks(cfg, verbose=False):
    """(fraction name, fraction folder, target, run) of every training run, in task order."""
    fractions = get_fractions(cfg)
    cohort_targets = check_inputs(cfg, fractions, verbose)
    if cfg['targets']=='all':
        targets = cohort_targets
    else:
        if unknown := [t for t in cfg['targets'] if t not in cohort_targets]:
            raise SystemExit('Targets not in the ablation datasets: '+str(unknown)+'. Targets: '+str(cohort_targets))
        targets = cfg['targets']
    runs = cfg['runs'] if cfg['runs'] is not None else list(range(1, cfg['num_runs']+1))
    return fractions, [(name, folder, target, run) for name, folder in fractions for target in targets for run in runs]


def data_paths(cfg, name):
    """The files of the preprocessed fraction (names as preprocess_chronicle.py writes them next to --out)."""
    base = os.path.join(cfg['data_dir'], name)
    return {'pkl':base+'.pkl', 'label_scalers':base+'_label_scalers.pkl', 'targets':base+'_targets.txt',
            'source':base+'_source.json'}


def source_files(cfg, folder):
    """Every input of the preprocessing of a fraction: path, size and modification time."""
    paths = [split_csv(folder, s) for s in SPLITS]+[folder/'scalers'/'label_scalers.pkl', Path(cfg['global_format'])]
    out = []
    for p in paths:
        p = p.resolve()
        if p.is_file():
            st = p.stat()
            out.append({'path':str(p), 'size':st.st_size, 'mtime_ns':st.st_mtime_ns})
        else:
            out.append({'path':str(p), 'missing':True})
    return out


def is_prepared(cfg, name, folder):
    """Whether the fraction is preprocessed from its current Chronicle files."""
    paths = data_paths(cfg, name)
    if not (os.path.isfile(paths['pkl']) and os.path.isfile(paths['source'])):
        return False
    with open(paths['source']) as f:
        return json.load(f).get('source')==source_files(cfg, folder)


def write_json(obj, path):
    """Atomically."""
    tmp = path+'.tmp'+str(os.getpid())
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def prepare(cfg, name, folder):
    """Preprocess one fraction with preprocess_chronicle.py and check its patients (see the header)."""
    paths = data_paths(cfg, name)
    if is_prepared(cfg, name, folder):
        print(name+': already preprocessed from the current Chronicle files, nothing to do ('+paths['pkl']+')')
        return
    os.makedirs(cfg['data_dir'], exist_ok=True)
    if os.path.exists(paths['source']): # no valid marker while the files are replaced
        os.remove(paths['source'])
    source = source_files(cfg, folder)
    tmp = tempfile.mkdtemp(dir=cfg['data_dir'], prefix='.tmp_'+name+'_')
    try:
        out = os.path.join(tmp, os.path.basename(paths['pkl']))
        cmd = [sys.executable, 'preprocess_chronicle.py', '--data_dir', str(folder), '--global_format',
               cfg['global_format'], '--out', out]
        print(name+': '+' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=SRC)
        if source_files(cfg, folder)!=source:
            raise SystemExit(str(folder)+': Chronicle\'s files changed during the preprocessing, run it again')

        # the patients of every split must be Chronicle's patients of that split
        with open(out, 'rb') as f:
            _, _, train_ids, val_ids, test_ids = pickle.load(f)
        patients = {}
        for s, ids in zip(SPLITS, [train_ids, val_ids, test_ids]):
            ids, chronicle = as_ids(ids), patient_list(folder, s)
            if extra := ids-chronicle:
                raise SystemExit(name+': '+str(len(extra))+' '+s+' patients of the pickle are not in Chronicle\'s '
                                 +s+' patients of '+str(folder)+', e.g. '+str(sorted(extra, key=str)[:5]))
            patients[s] = {'chronicle':len(chronicle), 'strats':len(ids), 'without_schema_feature':len(chronicle-ids)}
        print(name+': patients per split (Chronicle, in the pickle, left out without any feature of the schema): '
              +str(patients), flush=True)

        for key in ['pkl', 'label_scalers', 'targets']:
            src = os.path.join(tmp, os.path.basename(paths[key]))
            if os.path.exists(src):
                os.replace(src, paths[key])
            elif os.path.exists(paths[key]): # e.g. no label scalers: no stale copy of an earlier version
                os.remove(paths[key])
        write_json({'chronicle_dir':str(folder.resolve()), 'source':source, 'patients':patients}, paths['source'])
        print(name+': saved '+paths['pkl'])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def task_argv(cfg, name, target, run):
    """Arguments of main.py for one training run: those of train_chronicle.py, plus the data and output folder."""
    return main_args(cfg, target, run)+['--data_path', data_paths(cfg, name)['pkl'],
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
    mode.add_argument('--prepare', type=int, default=None, help='preprocess this fraction (SLURM array task id)')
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
        print('Preprocessing '+str(args.prepare)+' of '+str(len(fractions))+': '+name+' ('+str(folder)+')', flush=True)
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
    if not is_prepared(cfg, name, folder):
        raise SystemExit(name+' is not preprocessed from the current Chronicle files ('+data_paths(cfg, name)['pkl']
                         +'): submit with "bash scripts/patient_ablation.sbatch", which preprocesses first')
    argv = task_argv(cfg, name, target, run)
    out = run_folder(argv)
    log = out/'log.txt'
    if not cfg['overwrite'] and log.is_file() and FINISHED in log.read_text(errors='replace'):
        print('Already finished, skipped (overwrite: false): '+str(out))
        return
    print('python main.py '+' '.join(argv), flush=True)
    os.execv(sys.executable, [sys.executable, 'main.py']+argv)


if __name__=='__main__':
    main()
