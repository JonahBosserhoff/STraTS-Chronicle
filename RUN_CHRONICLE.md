# STraTS auf Chronicle-Daten – Kurzanleitung

## Aufbau

Alles wird aus dem Repo-Root gestartet. Einstellungen stehen in `configs/`, die SLURM-Skripte in `scripts/`:

| Schritt | Skript | Config |
|---|---|---|
| Preprocessing (einmal) | `scripts/preprocess_chronicle.sbatch` | – (`CHRONICLE_DATA_DIR`, `GLOBAL_FORMAT` im Terminal) |
| Training | `scripts/train_chronicle.sbatch` (mit **bash** starten, nicht sbatch) | `configs/train_chronicle.yaml` |
| Externe Validierung | `scripts/external_validation.sbatch` | `configs/external_validation.yaml` |
| Feature-Ablation | `scripts/ablation.sbatch` | `configs/ablation.yaml` |
| Patienten-Ablation | `scripts/patient_ablation.sbatch` (mit **bash** starten) | `configs/patient_ablation.yaml` |

Eine andere Config gibt man mit `CONFIG=<pfad relativ zum Repo-Root>` vor dem Befehl an, z. B.
`CONFIG=configs/train_os_only.yaml bash scripts/train_chronicle.sbatch`.

## Target (Label) wählen

Pro Lauf wird **genau ein** Chronicle-Target gelernt (ein Output-Head). Welche Targets trainiert
werden, steht in `configs/train_chronicle.yaml` unter `targets` (`all` = alle Targets der Kohorte,
oder eine Liste). `scripts/train_chronicle.sbatch` startet für jedes Target und jeden Run einen
eigenen Lauf von `src/main.py --target <T>` auf einer eigenen GPU (SLURM-Job-Array).

```yaml
targets: all                                    # alle Targets der Kohorte
targets: [OS, TTNT, label_min_lab_hemoglobin_60_days]
num_runs: 5                                     # 5 Seeds pro Target (run:1o5 … 5o5); 1 = nur ein Lauf (run:1o1)
runs: null                                      # oder z. B. [2] / [2, 5]: nur diese Runs (fehlgeschlagene wiederholen)
max_parallel: 4                                 # höchstens so viele GPUs gleichzeitig
```

```bash
bash scripts/train_chronicle.sbatch --list      # zeigt nur die Läufe der Config, schickt nichts ab
bash scripts/train_chronicle.sbatch             # schickt alle Läufe als Job-Array ab
```

- **Die 5 Runs sind keine 5-fache Kreuzvalidierung:** Alle Runs nutzen dieselben Train/Val/Test-
  Patienten aus chronicle-preprocess und unterscheiden sich nur im Trainings-Seed.
- **Mit `bash`, nicht `sbatch` starten:** Das Skript liest die Config, berechnet daraus die
  Array-Größe (#Targets × #Runs) und schickt sich selbst per `sbatch --array=…` ab. Die Läufe
  verwenden eine Kopie der Config (`outputs/submitted_configs/`), man kann die Config also
  weiterbearbeiten, während die Jobs warten. `sbatch scripts/train_chronicle.sbatch` geht nur bei
  genau einem Lauf (ein Target, ein Run).
- **Welche Targets es gibt:** Das Preprocessing schreibt sie am Ende in `strats_prep-<jobid>.out`
  (`Targets (choose one with main.py --target): [...]`) und nach
  `data/processed/chronicle_targets.txt` (daraus liest `targets: all`). Möglich sind alle Survival-Targets
  (`<T>_TIME`/`<T>_EVENT`-Paar, z. B. `OS`, `TTNT`) und jede `label_*`-Spalte der Kohorte. Ein
  falscher Name bricht den Lauf sofort ab und listet die verfügbaren Targets.
- **Ein Preprocessing für alle Targets.** Nach dem Wechsel des Targets muss nichts neu
  vorverarbeitet werden. Nur ein `chronicle.pkl` aus der Zeit vor `--target` muss einmal neu
  erzeugt werden (sonst Fehlermeldung „old OS-only format“).
- **Der Typ wird automatisch erkannt** (wie in Chronicle), daraus folgen Loss und Metrik:

  | Target | erkannt an | Loss | Metrik (Checkpoint-Auswahl auf val) |
  |---|---|---|---|
  | Survival | Spaltenpaar `<T>_TIME` / `<T>_EVENT` | Cox (Breslow) | C-Index |
  | Binär | `label_*` enthält nur 0/1 | BCE mit Logits | ROC AUC |
  | Regression | jedes andere `label_*` | MSE | Pearson r |

- **Log pro Lauf:** `strats_chronicle-<arrayjobid>_<taskid>.out`; die erste Zeile nennt Target
  und Run, die zweite den genauen `main.py`-Aufruf.
- **Ergebnisse** liegen in
  `outputs/chronicle/strats,…|target:<TARGET>|train_frac:1.0|run:<r>o<n>/`: `log.txt`,
  `checkpoint_best.bin`, `inference.pkl`, `predictions_test.csv` (die 10 gezogenen Tage pro
  Patient) und `predictions_test_all_days.csv` (alle Tage mit Target), beide zusätzlich als `…_raw.csv`
  (gleiche Zeilen, aber unskaliert = direkter Modell-Output und Label wie im Training; nur bei
  Regression verschieden, bei Binär sind beide Logits, bei Survival Risk-Scores). Das Endergebnis steht in
  `log.txt` unter `Test res of the best checkpoint` (bei Regression/Binär zusätzlich
  `…, all days with a target`).
- **Overall-Evaluation** (C-Index / AUROC wie Chronicle) ist nicht mehr in diesem Repo, sie läuft in
  einem eigenen Repo auf den gespeicherten Vorhersagedateien.
- **Vorhersagedateien wie bei Chronicle:** Spalten `patient_id, draw, day, prediction` plus
  `time, event` (Survival) bzw. `ground_truth` (Regression/Binär). Bei Regression stehen
  `prediction` und `ground_truth` in **Originaleinheiten** (z. B. g/dL). Zurückgerechnet wird mit
  Chronicles `label_scalers.pkl`, die das Preprocessing nach
  `data/processed/chronicle_label_scalers.pkl` kopiert. Die Metriken im Log werden wie bei
  Chronicle auf den skalierten Werten berechnet. Fehlt die Scaler-Datei, steht eine `WARNING` in
  `log.txt` und die Werte bleiben skaliert. Binär: `prediction` = Logit
  (Wahrscheinlichkeit = `1/(1+exp(-prediction))`). Survival: `prediction` = Risk-Score,
  `time` = verbleibende Tage ab `day`.
- **Hyperparameter** (Epochen, Patience, Lernrate, …) stehen in `configs/train_chronicle.yaml`
  unter `hyperparameters` und werden als `--<name> <wert>` an `src/main.py` übergeben (jedes
  Argument von `main.py` geht, `null` = Default aus `parse_args`). `dataset`, `target`, `run` und
  `train_frac` (1.0) setzt das Skript selbst.
- **Externe Validierung:** Das Target kommt automatisch aus dem trainierten Lauf (`model_dir` in
  `configs/external_validation.yaml`). Inference läuft nur auf dem Test-Split der externen Kohorte:
  der einen `*_test.csv` im Ordner `data_dir` (Output von `chronicle-preprocess`). Sie muss schon mit
  den Scalern der Trainingskohorte skaliert sein (`--pretrained-scaler-dir`), das Skript skaliert
  nicht nochmal. Sie braucht die Spalten des Targets. Regressions-Vorhersagen werden mit dem
  Label-Scaler des Trainingslaufs (in `inference.pkl`) in Originaleinheiten gespeichert.

## Feature-Ablation

Wie stark hängt ein trainiertes Modell an seinen Features? `scripts/ablation.sbatch` lädt jedes
trainierte Modell und rechnet Inference auf dem Test-Split, wobei ein Prozentsatz aller Features
maskiert ist (Default 10 %, 20 %, …, 90 %). Kein Training. Einstellungen in `configs/ablation.yaml`:

```yaml
results_dir: ../outputs/chronicle      # Trainingsläufe
targets: all                           # alle Labels der Kohorte, oder eine Liste
runs: null                             # alle gefundenen Runs, oder z. B. ["1o5"]
chronicle_ablation: null               # Ordner von Chronicles Feature-Ablation: dieselben Features maskieren
percentages: [10, 20, 30, 40, 50, 60, 70, 80, 90]
num_mask_draws: 1                      # >1: mehrere unabhängige Feature-Sets pro Prozentsatz
include_static: true                   # age_at_diagnosis / gender_female mit maskieren
output_dir: ../outputs/chronicle_ablation/
```

```bash
sbatch scripts/ablation.sbatch                  # alle Modelle in einem Job
sbatch --array=0-3 scripts/ablation.sbatch      # auf 4 GPUs verteilt (gleicher output_dir)
```

- **Welche Modelle:** Für jedes Label jeder fertige Lauf in `results_dir` (mit
  `checkpoint_best.bin`, `inference.pkl` und „Test res of the best checkpoint“ im Log). Ein Label
  ohne Modell wird übersprungen, ebenso ein unfertiger Lauf. Beides steht am Ende im Log.
- **Dieselben Features wie Chronicle:** Mit `chronicle_ablation` (z. B.
  `/homes/jbosserhoff/Chronicle/runs/feature_ablation`) wird nichts gezogen. Jede
  `dropped_features.csv` darunter (beliebig tief, z. B. `percent_10/fold_5/dropped_features.csv`, von
  `chronicle-evaluate ... feature_ablation_percent=10 feature_ablation_fold=5`) ist eine Stufe, und
  STraTS maskiert genau die Features, die Chronicle dort entfernt hat. Prozentsatz und Fold kommen aus
  der Datei (bei einer leeren Datei aus den Ordnernamen `percent_<p>` / `fold_<f>`), der Fold wird
  zum Mask-Draw (`mask10_draw5/`). `percentages: null` nimmt jede gefundene Stufe, eine Liste nur diese
  Prozentsätze (0 braucht keine Datei). `num_mask_draws`, `include_static` und `seed` werden dann nicht
  benutzt. Features, die das STraTS-Modell nicht kennt (z. B. nur außerhalb des Train-Splits
  beobachtet), sind ohnehin nicht in seiner Eingabe. Sie werden geloggt (`in_model` = false in
  `masked_features.csv`, `num_masked_unknown` in den Ergebnissen).
- **Welche Features (ohne `chronicle_ablation`):** Der Pool sind alle Features, die das Modell kennt: das Variablen-Vokabular
  (jedes Zeitreihen-Feature des Train-Splits, gleich für alle Labels) plus, mit `include_static`, die
  beiden statischen Features. Davon werden round(p % × Anzahl) zufällig gezogen.
- **Jeder Prozentsatz wird neu gezogen**, unabhängig von den anderen (die 20 % enthalten nicht die
  10 %). Die Ziehung hängt nur von `seed`, Prozentsatz und Mask-Draw ab. Alle Modelle (alle Labels,
  alle Runs) bekommen bei gleichem Prozentsatz also dieselben maskierten Features und sind direkt
  vergleichbar. Welche das sind, steht in `masked_features.csv`.
- **Maskieren heißt:** Ein Zeitreihen-Feature wird aus den Testdaten entfernt, als wäre es nie
  gemessen worden (die letzten 880 Beobachtungen kommen dann aus den übrigen Features). Ein
  statisches Feature wird auf den Train-Mittelwert gesetzt, wie ein fehlender Wert.
- **Gleiche Testdaten wie am Trainingsende:** Patienten, Schnitt-Tage (Seed und `num_eval_draws` des
  Laufs), Normalisierung und Metrik sind identisch, nur die Eingabe ändert sich. Mit `0` in
  `percentages` kommt exakt „Test res of the best checkpoint“ aus dem Trainingslog heraus. Wurden
  die Daten seit dem Training neu vorverarbeitet (andere Normalisierung), bricht die Ablation für
  dieses Modell mit Fehlermeldung ab.
- **Leere Tage und Patienten:** Chronicle sagt einen Tag über das `<CLS>`-Token nach den
  Beobachtungen dieses Tages vorher. Ein Tag, an dem nach dem Maskieren keine Beobachtung mehr übrig
  ist, wird deshalb auch in STraTS nicht ausgewertet (Anteil: `days_dropped_frac`). Als Beobachtung
  zählen Zeitreihen und nicht maskierte statische Features, denn in Chronicle sind Alter und
  Geschlecht Beobachtungen wie alle anderen. Ein Test-Patient ohne einen solchen Tag fällt ganz raus
  (`num_patients_dropped`). Die zufälligen Test-Tage werden mit dem Seed des Laufs neu aus den
  übrigen Tagen gezogen, wie Chronicle seine Tage aus den vorhergesagten zieht. Ohne Maskierung sind
  das genau die Ziehungen des Trainingslaufs.
- **Leere Historie:** Bleibt bis zum Schnitt-Tag nur ein statisches Feature übrig und keine
  Zeitreihen-Beobachtung, kann STraTS über die leere Sequenz nicht attenden. Diese Schnitte werden nur
  aus den statischen Features vorhergesagt (Zeitreihen-Embedding = 0). Ihr Anteil steht in der Spalte
  `empty_frac`.
- **Ergebnis** in `output_dir`: `ablation_results.csv` (eine Zeile pro Modell, Prozentsatz und
  Mask-Draw: `metric`, `value`, `std` wie im Trainingslog, bei Regression/Binär auch
  `value_all_days`; außerdem `obs_masked_frac` = Anteil entfernter Test-Beobachtungen und
  `empty_frac`). Pro Modell ein Ordner mit `results.csv`,
  `masked_features.csv`, `log.txt` und, mit `save_predictions`, den Vorhersagen pro Prozentsatz
  (`mask<p>_draw<d>/predictions_test*.csv`).
- `ablation_results.csv` wird aus allen Modell-Ordnern in `output_dir` zusammengeführt. Für
  andere Einstellungen deshalb einen neuen `output_dir` nehmen.

## Patienten-Ablation

Wie gut wird STraTS mit weniger Trainingspatienten, im direkten Vergleich mit Chronicle? STraTS wird
auf **denselben Daten wie der normale Lauf** (`data/processed/chronicle.pkl`) trainiert, aber pro
Fraktion nur mit den Train-Patienten von Chronicles Patienten-Ablation. Das läuft für jede Fraktion,
jedes Label und jeden Run, alles mit einem Befehl:

```bash
bash scripts/patient_ablation.sbatch --list     # prüft die Eingaben, zeigt die Läufe, schickt nichts ab
bash scripts/patient_ablation.sbatch            # prüft, dann Datenvorbereitung + Training (startet danach)
```

```yaml
data_path: ../data/processed/chronicle.pkl       # Daten des normalen STraTS-Laufs
patient_lists: <Pfad>                            # PFLICHT: Ordner von Chronicles aktueller Patienten-Ablation
fractions: null                                  # alle ablation_<f>-Ordner, oder z. B. [0.1, 0.5]
targets: all
num_runs: 1                                      # wie Chronicles Ablation: ein Lauf pro Fraktion und Label
overwrite: false                                 # fertige Läufe (auf genau diesen Daten) überspringen
hyperparameters: ...                             # wie configs/train_chronicle.yaml
```

- **`patient_lists` muss gesetzt werden** (kein Default, damit nie alte Listen benutzt werden): der
  Ordner von Chronicles aktueller Patienten-Ablation, mit der Chronicles Ablations-Läufe trainiert
  wurden. Ohne Pfad bricht das Skript ab und schickt nichts ab.
- **Daten = normaler Lauf:** Beobachtungen, Labels, Val-/Test-Patienten und Label-Scaler kommen
  unverändert aus `data_path`. Aus `patient_lists` werden nur die Patientenlisten gelesen
  (`train_patients.csv` usw. pro `ablation_<f>`, Spalte `patient_id` oder das ältere Format mit
  Kopfzeile `0`). Es wird nichts neu gezogen. Ordner `ablation_missing_*` werden ignoriert.
- **Prüfungen:** Vor dem Abschicken wird geprüft, dass Chronicles Val/Test in jeder Fraktion gleich
  sind und dass die Splits disjunkt sind. Im Vorbereitungs-Job wird gegen die Daten geprüft: Chronicles
  Val/Test müssen genau Val/Test der Daten sein, und jeder Train-Patient muss ein Train-Patient der
  Daten sein. Bei einem Fehler startet das Training nicht. Patienten, die gar nicht in den Daten sind
  (beim Preprocessing ohne Schema-Feature rausgefallen), werden gezählt (`ablation_<f>_source.json`).
- **Ablauf:** Ein CPU-Job pro Fraktion schreibt `data/processed/patient_ablation/ablation_<f>.pkl`
  (= `chronicle.pkl` nur mit den Train-Patienten der Fraktion). Das passiert nur neu, wenn sich
  `chronicle.pkl` oder die Listen geändert haben. Das Training (ein `main.py`-Lauf pro Fraktion × Label
  × Run) startet erst, wenn alle Vorbereitungs-Jobs erfolgreich waren.
- **Ergebnisse** in `outputs/chronicle/patient_ablation/ablation_<f>/<Run-Ordner>/`, wie ein normaler
  Trainingslauf, plus `data_source.json` (auf welchen Daten trainiert wurde). Fraktion 1.0 sind die
  normalen Läufe in `outputs/chronicle/`.
- **Gleiche Val-/Testtage wie der normale Lauf:** Jeder Lauf bekommt `--eval_cuts_from chronicle.pkl`. Die 10
  zufälligen Val- und Testtage pro Patient werden nicht neu gezogen, sondern aus dem normalen Lauf
  übernommen (neu gezogen hingen sie von den Train-Patienten ab). Das Log zeigt, wie viele übernommen
  wurden (`test cut days taken from the normal run: … of …`).
- **Gleiche Testdaten prüfen** (ohne Training, sobald die Vorbereitungs-Jobs fertig sind):
  `sbatch scripts/check_patient_ablation.sbatch`. Für jede Fraktion × Label werden Testpatienten und die
  10 gezogenen Testtage mit dem normalen Lauf verglichen (`OK`/`DIFF` pro Zeile in
  `check_patient_ablation-<job>.out`).
- **Nach einem Fehler einfach nochmal abschicken:** Ein Lauf wird nur übersprungen, wenn er fertig ist
  und auf genau den aktuellen Daten trainiert wurde. Sonst wird er neu trainiert (neues `log.txt`).

## Run

Ausgangspunkt: Du hast nur den Chronicle-Ordner (aus chronicle-preprocess, mit Scalern usw.) und die Global-Format-CSV.

```bash
git clone -b benchmarking-chronicle https://github.com/JonahBosserhoff/STraTS-Chronicle.git
cd STraTS-Chronicle

python3.10 -m venv ~/venvs/strats
source ~/venvs/strats/bin/activate
pip install --upgrade pip
pip install "numpy<2" pandas pytz tqdm matplotlib scikit-learn lifelines pyyaml torch transformers==4.35.2

# einmal, für alle Targets; gibt am Ende die verfügbaren Targets aus
CHRONICLE_DATA_DIR=/pfad/zum/chronicle_ordner GLOBAL_FORMAT=/pfad/zum/global_format.csv sbatch scripts/preprocess_chronicle.sbatch

# Training: Targets, Runs, Hyperparameter in configs/train_chronicle.yaml, dann (mit bash!)
bash scripts/train_chronicle.sbatch

# Externe Validierung (nur Inference): Pfade in configs/external_validation.yaml eintragen, dann
sbatch scripts/external_validation.sbatch

# Feature-Ablation (nur Inference): configs/ablation.yaml, dann
sbatch scripts/ablation.sbatch

# Patienten-Ablation (normale Daten, Train-Patienten aus Chronicles Ablation): configs/patient_ablation.yaml, dann (mit bash!)
bash scripts/patient_ablation.sbatch

# *_raw.csv in fertigen Läufen nachträglich ergänzen (nur Inference, vorhandene Dateien bleiben unverändert)
# Läufe, Datenpfad und Ausgabeordner in configs/inference.yaml, dann
sbatch scripts/inference.sbatch
```

Gelesen werden aus dem Chronicle-Ordner die drei `*_{train,val,test}.csv` (Splits, schon
skaliert) und `scalers/label_scalers.pkl` (nur, um Regressions-Vorhersagen in Originaleinheiten
zu speichern). Für die externe Validierung wird aus deren Chronicle-Ordner nur `*_test.csv` gelesen.

**Schneller als vorher:** Der Test-Split wird nur noch einmal am Ende mit dem besten Checkpoint
ausgewertet statt in jeder Epoche (`eval_during_training: eval_train` in
`configs/train_chronicle.yaml`). Checkpoint und Testergebnis bleiben gleich, pro Epoche spart das
ca. 20 % Zeit. Außerdem rechnet `scripts/train_chronicle.sbatch` mehrere Seeds/Targets gleichzeitig
auf mehreren GPUs.

## Änderungen gegenüber dem Original-Repo

Original: [sindhura97/STraTS](https://github.com/sindhura97/STraTS), letzter Commit `e936cda`
(„Create LICENSE“, 2024-08-03). Den vollständigen Diff zeigt `git diff e936cda`.

### Unverändert

`src/dataset.py`, `src/dataset_pretrain.py`, `src/evaluator.py`, `src/evaluator_pretrain.py`,
`src/utils.py`, `src/modeling_gru.py`, `src/modeling_grud.py`, `src/modeling_interpnet.py`,
`src/modeling_sand.py`, `src/modeling_tcn.py`, `src/preprocess_physionet_2012.py`,
`src/preprocess_mimic_iii_large.py`, `LICENSE`. Die Original-Datensätze (PhysioNet-2012,
MIMIC-III) und -Modelle laufen wie im Original. Alle Chronicle-Änderungen greifen nur mit
`--dataset chronicle`. Einzige Ausnahmen sind der CPU-Fallback in `main.py` und die
vektorisierte Variable-Dropout-Schleife in `modeling_strats.py` (gleiches Ergebnis, siehe unten).

### Geänderte Original-Dateien

**`src/main.py`**
- Neue Argumente:
  - `--target` (Default `OS`): das zu lernende Chronicle-Target.
  - `--num_eval_draws` (Default 10): zufällige Schnitt-Tage pro Patient für die Evaluation.
  - `--data_path` (Default: `data/processed/chronicle.pkl`): ein anderes vorverarbeitetes Pickle, z. B. eine
    Fraktion der Patienten-Ablation. Die Label-Scaler werden dann daneben gelesen
    (`<name>_label_scalers.pkl`). Nur mit `--dataset chronicle`.
  - `--eval_cuts_from` (Default: keins): Val-/Testtage aus dem Datensatz dieses Pickles übernehmen statt
    sie zu ziehen (Patienten-Ablation). Ohne die Option ist alles wie vorher.
  - `--eval_during_training` (Default `eval_train,test` = Originalverhalten): welche Splits
    neben val bei jeder Validierung ausgewertet werden. Ein anderer Wert ist nur mit
    `--dataset chronicle` erlaubt.
- Ausgabeordner: Mit `--dataset chronicle` steht zusätzlich `|target:<TARGET>` vor `|train_frac:`.
- Gerät: `cuda` falls verfügbar, sonst CPU. Das Original nutzt immer `cuda` und bricht ohne GPU ab.
- Mit `--dataset chronicle`:
  - Lädt `ChronicleDataset` und `SurvivalEvaluator`.
  - Erlaubt nur `--model_type strats`/`istrats`, kein `--pretrain` und kein `--load_ckpt_path`.
  - Lädt bei Regression Chronicles Label-Scaler des Targets
    (`data/processed/chronicle_label_scalers.pkl`), damit die Vorhersagen in Originaleinheiten
    gespeichert werden.
  - Speichert `inference.pkl` (Argumente des Laufs, Normalisierungsstatistik, Label-Scaler) für
    die externe Validierung.
- Bei Schritt -1 und jeder Validierung werden die Splits aus `--eval_during_training`
  ausgewertet statt fest `eval_train` und `test`.
- Checkpoint-Auswahl mit `--dataset chronicle`: Validierungsmetrik des Targets (`c_index`,
  `correlation` oder `auc`) statt `auprc+auroc`. Patience und Early Stopping sind wie im Original.
- Am Ende (nur Chronicle): Der beste Checkpoint wird geladen, auf test ausgewertet und als
  `predictions_test.csv` gespeichert. Zusätzlich werden die Vorhersagen für alle Tage mit
  Target gespeichert (`predictions_test_all_days.csv`), beide auch unskaliert (`…_raw.csv`). Bei Regression/Binär steht deren Metrik
  auch im Log, bei Survival nicht (ein C-Index über alle Tage aller Patienten ist nicht der von
  Chronicle). Wird test nicht während des Trainings
  ausgewertet, verweist die Zeile `Final test res` darauf.

**`src/models.py`**
- Neue Funktion `cox_loss`: negative Cox-Partial-Log-Likelihood (Breslow, ohne
  Tie-Korrektur), Risk-Set = Batch, wie `chronicle.losses.cox_loss`.
- `TimeSeriesModel`: Mit `--dataset chronicle` liefert der Output-Head (weiterhin ein
  `nn.Linear(…, 1)`) einen Logit bzw. Wert. Der Loss hängt vom Target-Typ ab: `cox_loss`
  (Survival), `F.mse_loss` (Regression), `F.binary_cross_entropy_with_logits` ohne
  `pos_weight` (Binär). Ohne Labels gibt das Modell den Rohwert zurück (Risk-Score, Wert oder
  Logit). Der Original-Pfad (BCE mit `pos_class_weight`) ist unverändert.

**`src/modeling_strats.py`**
- Variable-Dropout im Training vektorisiert:
  `obs_mask*(1-var_mask.gather(1, varis.long()))` statt einer Schleife über alle `V` Variablen.
  Das maskiert exakt dieselben Beobachtungen, ist aber bei Chronicles ~800 Variablen viel
  schneller.

**`README.md`**
- Der Originaltext ist unverändert. Neu ist der Abschnitt „Benchmarking on Chronicle data“.

**`run_main.sh`**
- Gelöscht (Commit `86c95ac`). Das war das Original-Skript für die PhysioNet-/MIMIC-Experimente.
  Der Original-Teil der README verweist noch darauf.

### Neue Dateien

| Datei | Inhalt |
|---|---|
| `src/preprocess_chronicle.py` | Chronicle-CSVs (`*_{train,val,test}.csv`) → `data/processed/chronicle.pkl` = `[data, oc, train_ids, val_ids, test_ids]`. `data`: ein Triplet (`ts_id, day, variable, value`) pro Beobachtung, nur Features aus dem Schema. `oc`: pro Patient und Tag alle Targets, aus der ersten Zeile des Tages. Kopiert außerdem `scalers/label_scalers.pkl` nach `data/processed/chronicle_label_scalers.pkl` und schreibt die Target-Namen nach `data/processed/chronicle_targets.txt`. |
| `src/dataset_chronicle.py` | Dataset: Historie bis zu einem Schnitt-Tag, Label des gewählten Targets an diesem Tag, Normalisierung, Batches |
| `src/evaluator_survival.py` | Metrik je Target-Typ (C-Index / Pearson r / ROC AUC), Mittel ± Std über die Ziehungen (auf skalierten Werten), Speichern der Vorhersagen (Regression in Originaleinheiten, wie Chronicle; `…_raw.csv` unskaliert) |
| `src/external_validation.py`, `configs/external_validation.yaml`, `scripts/external_validation.sbatch` | Inference eines trainierten Modells auf einer externen Kohorte |
| `src/ablation.py`, `configs/ablation.yaml`, `scripts/ablation.sbatch` | Feature-Ablation: Inference auf dem Test-Split mit einem Prozentsatz der Features maskiert |
| `src/patient_ablation.py`, `configs/patient_ablation.yaml`, `scripts/patient_ablation.sbatch`, `scripts/patient_ablation_prep.sbatch` | Patienten-Ablation: Training auf den normalen Daten mit den Train-Patienten jeder Fraktion von Chronicles Patienten-Ablation, Vorbereitung + Training mit einem Befehl |
| `src/chronicle_runs.py` | Run-Ordner finden (`find_runs`) und Namen der Vorhersagedateien, für `ablation.py` und `inference.py` |
| `src/inference.py`, `configs/inference.yaml`, `scripts/inference.sbatch` | Inference fertiger Läufe auf dem Test-Split, ergänzt `predictions_test_raw.csv` und `predictions_test_all_days_raw.csv` |
| `src/train_chronicle.py`, `configs/train_chronicle.yaml`, `scripts/train_chronicle.sbatch` | Training: Config → ein `main.py`-Lauf pro Target × Run, als SLURM-Job-Array (eine GPU pro Lauf) |
| `scripts/preprocess_chronicle.sbatch` | SLURM: Preprocessing (CPU) |
| `RUN_CHRONICLE.md` | diese Anleitung |
| `.gitignore` | `data/`, `outputs/`, `.DS_Store`, SLURM-Logs werden nicht versioniert |

Zusätzlich sind 15 Dateien `src/__pycache__/*.pyc` mit eingecheckt (Commit `9e32359`).
Das sind Python-Cache-Dateien ohne Wirkung auf die Ergebnisse.

### Methodische Unterschiede zur Original-STraTS-Pipeline

| | Original (PhysioNet / MIMIC-III) | Chronicle |
|---|---|---|
| Aufgabe | Mortalität, binär, ein festes Beobachtungsfenster (MIMIC-III: erste 24 h, PhysioNet-2012: 48 h) | ein frei wählbares Chronicle-Target: Survival, Regression oder Binär |
| Zeitachse | Minuten seit Aufnahme | Tage seit Erstdiagnose (`time_since_initial_diagnosis`), skaliert auf [-1, 1] mit dem maximalen Tag im Train-Split |
| Vorhersagezeitpunkt | Ende des Fensters, eine Sequenz pro Patient | Schnitt an einem beobachteten Tag mit Target: alle Beobachtungen bis einschließlich dieses Tages, Label an diesem Tag (wie Chronicles `<CLS>`-Token). Training: neuer zufälliger Schnitt-Tag bei jedem Ziehen des Patienten. Evaluation: 10 feste zufällige Schnitt-Tage pro Patient (Seed `--seed`). |
| Mehr als `--max_obs` (880) Beobachtungen | zufällige 880 (einmal beim Laden gezogen) | die letzten 880 bis zum Schnitt-Tag |
| Loss / Metrik | BCE mit `pos_weight` / AUROC, AUPRC, minRP | siehe Tabelle oben; Metrik als Mittel ± Std über die 10 Ziehungen (wie Chronicles `c_index_samples`). Bei Regression/Binär zusätzlich über alle Tage mit Target (wie Chronicle). |
| Checkpoint-Auswahl | `auprc+auroc` auf val | Metrik des Targets auf val |
| Splits | eigener Split; `--train_frac`/`--run` wählen eine Teilmenge | die Patienten-Splits von `chronicle-preprocess`. `--train_frac` muss 1.0 sein, `--run` ändert nur den Trainings-Seed. |
| Statische Variablen (`demo`) | MIMIC-III: Age, Gender; PhysioNet-2012: Age, Gender, Height, ICUType | `age_at_diagnosis`, `gender_female`; fehlende Werte mit dem Train-Mittel gefüllt, dann z-standardisiert |
| Normalisierung | z-Score pro Variable (Train), Std 0 → 1 | zusätzlich zu Chronicles Scaling z-Score pro Variable (Train-Patienten mit Zeitreihendaten, unabhängig vom Target); Std 0 oder undefiniert (Variable nur einmal gesehen) → 1 |
| Patienten | alle | Patienten ohne Zeitreihen-Beobachtung und, je Target, ohne einen Tag mit Target werden entfernt (Anzahl im Log) |
| Pretraining | optional (self-supervised) | nicht unterstützt (STraTS-(ss-)-Setting) |

Hyperparameter in `configs/train_chronicle.yaml` wie die STraTS-(ss-)-Läufe im Original-`run_main.sh`:
`hid_dim 64, num_layers 2, num_heads 16, dropout 0.2, attention_dropout 0.2, lr 5e-4`,
`max_epochs 50, patience 10`, Batch-Größe 16 (= Default von `main.py`).

Weitere Unterschiede zu Chronicle selbst (Multi-Task, Batch-Größe 128, bis 30 000
Beobachtungen, …) stehen in der README unter „Differences to Chronicle“.
