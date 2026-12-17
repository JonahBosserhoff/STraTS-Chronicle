"""Check of the patient ablation, no training: is every fraction tested on the same test data as the normal run?

For every fraction (data_dir/ablation_<f>.pkl, written by the preparation jobs of scripts/patient_ablation.sbatch) and
every target, the test set is built exactly as main.py builds it (ChronicleDataset with the seed, num_eval_draws and
max_obs of the config) and compared with the one of data_path (the normal run):
- test patients: the same? (STraTS takes its vocabulary from the train patients, so a test patient with only
  variables never seen by the train patients of a small fraction would drop out)
- the num_eval_draws random test days per patient (predictions_test.csv): the same? (the training runs take them from
  the normal run, main.py --eval_cuts_from, as built here; a day can only differ if it is no cut day in the fraction)
predictions_test_all_days.csv always holds every test day with a target, whatever the drawn days.

    sbatch scripts/check_patient_ablation.sbatch                   (or: cd src && python check_patient_ablation.py)
    CONFIG=configs/other.yaml sbatch scripts/check_patient_ablation.sbatch

Prints one line per fraction x target (OK / DIFF) and a summary; exit code 1 if anything differs.
"""
import argparse
import os
import pickle
import sys

import dataset_chronicle
from dataset_chronicle import ChronicleDataset
from patient_ablation import SRC, data_paths, get_fractions, load_config
from preprocess_chronicle import cohort_targets


class Quiet:
    def write(self, *args, **kwargs):
        pass


class PickleCache:
    """pickle.load for ChronicleDataset that keeps the last two pickles in memory (the normal run's and one fraction's):
    every pickle is read once for all targets (ChronicleDataset does not change the objects it loads)."""
    def __init__(self):
        self.objs = {}

    def load(self, f):
        if f.name not in self.objs:
            if len(self.objs)>=2:
                self.objs.pop(next(k for k in self.objs if k!=self.keep))
            self.objs[f.name] = pickle.load(f)
        return self.objs[f.name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='../configs/patient_ablation.yaml')
    args = parser.parse_args()
    config = os.path.abspath(args.config)
    os.chdir(SRC)
    cfg = load_config(config)
    hyper = cfg['hyperparameters']
    defaults = {'seed':2023, 'num_eval_draws':10, 'max_obs':880, 'train_batch_size':16} # main.py defaults
    setting = {k:(hyper[k] if hyper.get(k) is not None else v) for k, v in defaults.items()}

    fractions = get_fractions(cfg)
    paths = [(name, data_paths(cfg, name)['pkl']) for name, _ in fractions]
    if missing := [p for _, p in paths if not os.path.isfile(p)]:
        raise SystemExit('Not prepared yet (the preparation jobs of scripts/patient_ablation.sbatch write them): '
                         +str(missing))
    targets = cohort_targets(cfg['data_path'])
    if cfg['targets']!='all':
        targets = [t for t in targets if t in cfg['targets']]
    print('Normal run: '+cfg['data_path']+'; fractions: '+str([n for n, _ in paths])+'; '+str(setting), flush=True)

    cache = PickleCache()
    cache.keep = os.path.abspath(cfg['data_path'])
    dataset_chronicle.pickle = argparse.Namespace(load=cache.load) # only ChronicleDataset's pickle.load is cached
    def test_set(path, target, reference=None):
        a = argparse.Namespace(dataset='chronicle', target=target, train_frac=1.0, data_path=os.path.abspath(path),
                               eval_cuts_from=reference, logger=Quiet(), **setting)
        d = ChronicleDataset(a)
        ids = d.ts_ids[d.splits['test']].tolist()
        return set(ids), [dict(zip(ids, c.tolist())) for c in d.eval_cuts['test']], len(d.splits['eval_train'])

    reference = {t:test_set(cfg['data_path'], t) for t in targets}
    num_diff = 0
    for name, path in paths:
        for t in targets:
            patients, cuts, num_eval_train = test_set(path, t, os.path.abspath(cfg['data_path'])) # as main.py
            ref_patients, ref_cuts, _ = reference[t]
            common = patients&ref_patients
            same = sum(c[p]==r[p] for c, r in zip(cuts, ref_cuts) for p in common)
            total = len(common)*setting['num_eval_draws']
            ok = patients==ref_patients and same==total
            num_diff += not ok
            print(('OK  ' if ok else 'DIFF')+' '+name+' '+t+' | test patients '+str(len(patients))+' of '
                  +str(len(ref_patients))+' (missing '+str(len(ref_patients-patients))+', extra '
                  +str(len(patients-ref_patients))+') | same test days '+str(same)+' of '+str(total)
                  +' | eval_train patients '+str(num_eval_train), flush=True)
    print('\nAll identical: every fraction is tested on the same patients and days as the normal run.' if num_diff==0
          else '\n'+str(num_diff)+' fraction x target combinations differ from the normal run (see DIFF above).')
    sys.exit(1 if num_diff else 0)


if __name__=='__main__':
    main()
