# S3 core protocol for shift-length XR: code, data and protocol

Supplementary materials for a position paper submitted to the SLEEP-XR workshop at
IEEE VR 2027 (under anonymous review; authors and citation to be added at camera-ready).

## Contents

| Path | Contents |
|---|---|
| `code/main.py` | Builds the figures, the evidence-map table rows, the three-process-model results and the protocol JSON. |
| `data/evidence_map.csv` | Coded evidence map of seven HMD studies with long exposures or manipulated sleep or time of day: exposure, sample size, control, what was measured (sick / sleepy / spent / vigilance / sleep–circadian), what each coding rests on, and notes. |
| `data/tpm_drift_8h.csv` | Predicted alertness at the start and end of an 8-h session, by start time (wake 07:00, no nap). Generated. |
| `data/confound_simulation.csv` | Mean and 95 % range of the pre–post and difference-in-differences estimates in the simulated study. Generated. |
| `protocol/s3_core_set.json` | The S3 (Sick–Sleepy–Spent) core protocol: design rules, measures, cadence, estimand and a long-format data dictionary. Generated. |
| `figures/` | Figures (PDF and PNG) and the evidence-map table rows (`table_evidence_map.tex`). Generated. |

## Reproduce

```bash
pip install -r requirements.txt
python code/main.py            # rebuilds data/, protocol/ and figures/
python code/main.py --selftest # also runs the mixed-model template on synthetic data (pipeline check only)
```

The script is deterministic (fixed seed), so the generated files are reproduced exactly.
Last verified on 2026-12-06 with Python 3.12, numpy 2.5, pandas 3.0, matplotlib 3.11,
scipy 1.18 and statsmodels 0.15. The three-process model uses the published default
parameters of Åkerstedt, Folkard and Portin (2004); see the `TPM` block in the script.

## Using the core protocol

`protocol/s3_core_set.json` is meant to be adopted or adapted by other groups so that
results can be pooled. It lists, for each probe type (`pre`, `micro`, `hourly`, `ssq`,
`after`), the instruments, the construct served and the scheduled times in hours from
session start, and it defines one long-format record per observation. Please keep the
field names of the data dictionary unchanged and record the clock time of every
measurement, not only time on task.

## Licence

CC BY 4.0; see `LICENSE`.
