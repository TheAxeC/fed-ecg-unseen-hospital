# fed-ecg-unseen-hospital: code

Code for scoring federated ECG models at a hospital that took no part in training, on the PhysioNet/CinC 2021 sources as clients: each source is left out in turn and scored without its labels. It serves the paper on modelling label conventions for an unseen hospital (in preparation, Journal of Biomedical Informatics). The folder is self-contained: the data fetch, the cache, the networks, the label handlings, the federated algorithms and the analysis are all here.

## What it computes

- For every arm (label handling, base algorithm, seed), a federated training run on all six sources and one with each source left out (`--holdout`), scored per (source, class) pair by diagnosis AUROC and AUPRC, the left-out source without any of its labels.
- The differences of the anchored annotation model against masking, absent-as-negative and FedMLP at the left-out source, per hospital and over classes, on all pairs, on the diagnoses held mostly by one or two training hospitals and on the rare ones, and how much a hospital's participation helps the others.
- The loss from in training to left out, per arm and per hospital.
- From the signals alone, with no model: RR irregularity of the atrial fibrillation and flutter recordings by source, and measured rate, rhythm and axis against the labels by source.

## Requirements

- Python 3.12.3 with the exact packages of `hpc/requirements-lock.txt`, among them torch 2.15.0 (the default PyPI CUDA build), numpy 2.5.5, scipy 1.18.1, wfdb 4.3.1 and pytest 9.2.0.
- One GPU per training run; the reported runs used NVIDIA A40 GPUs; a seed gives the same numbers again only on the GPU type it first ran on, so every run is pinned to A40 (`GPU_CONSTRAINT`, default `a40`) and the runs of one seed in different arms form a valid pair. A run took 16 to 48 minutes (the runs' own timings).
- The env is built once on the cluster login node with `bash -l hpc/env_build.sh`: it carries its own CPython 3.12.3 (`hpc/python.sh`) and installs `hpc/requirements-lock.txt` with no other resolution; `hpc/env_stage.sh` unpacks it per job and runs that Python.

## Data

- PhysioNet/CinC Challenge 2021 training set 1.0.3, open: `bash fetch_data.sh` fetches it to `~/data/physionet-challenge-2021` (or `PN2021_DIR`) and checks every file against PhysioNet's SHA256SUMS.txt, with the challenge's label tables in `evaluation-2021/` and the PTB-XL 1.0.1 `ptbxl_database.csv` in `ptbxl-1.0.1/`.
- The cache (`pn2021_signals.npy` and `pn2021_meta.npz`) is built by `python3 -m fedskew.physionet2021` into `~/data/fed-ecg-unseen-hospital-cache` (or `FLPART_CACHE`), a folder used by this code only; `run_all.sh` builds it as its first job, and `analysis/label_meaning.py` and `analysis/label_physiology.py` read a sample of it.

## Run

From the project folder on the cluster login node, with this folder as `code/`:

```bash
bash code/run_all.sh
```

It checks the env tarball and the raw set and submits 3 SLURM jobs in dependency order: the cache (`hpc/cache_pn.slurm`), one training array of 4 tasks on A40 GPUs (`hpc/train.slurm`) that runs the 168 training runs of `hpc/runs_unseen.txt` (24 runs on all six sources, then 144 with one source left out), 42 per task in the list's order, with a 30 h limit per task (72.0 GPU-h by the runs' own timings, 19.85 h for the heaviest task), then the four analysis scripts (`hpc/tables.slurm`). Every run trains, whatever `SKIP_DONE` or `DRY_RUN` the calling shell holds. A run that fails does not stop its task: the task goes on with the next run, then names the failed runs and exits 1, so the analysis job does not start. `hpc/train.slurm` also takes several run lists separated by commas in `RUNS`, skips the runs whose `result.json` exists with `SKIP_DONE=1` (for a resubmission), prints the runs a task selects without training with `DRY_RUN=1`, and runs without the env stage and the GPU check with `NO_STAGE=1` (for the local test only); `bash hpc/test-repro-layout.sh` checks the selection, the failure handling and the jobs `run_all.sh` submits, with stand-ins for the trainer and `sbatch`.

The analysis needs no GPU and reads `results/runs/` and the cache:

```bash
python3 code/analysis/unseen_no_labels.py > results/unseen_no_labels.txt
python3 code/analysis/unseen_loss.py
python3 code/analysis/label_meaning.py
python3 code/analysis/label_physiology.py
```

### Running on another cluster

`run_all.sh` reads its cluster settings from environment variables, each with the University of Twente value as its default (`hpc/cluster.sh`), and stops before it submits anything when one of them does not exist on the cluster it runs on:

| Variable | Default | What it sets |
| --- | --- | --- |
| `GPU_PARTITION` | `main-gpu` | partition of the GPU jobs |
| `GPU_GRES` | `gpu:1` | GPU request of each GPU job; empty: the `--gres` line of each job script |
| `GPU_CONSTRAINT` | `a40` | node feature of the GPU jobs (the GPU model); empty: any node |
| `GPU_EXCLUDE` | `ctit088` | nodes the GPU jobs avoid; empty: none |
| `CPU_PARTITION` | `main-gpu` | partition of the jobs that use no GPU; empty: the `--partition` line of each job script |
| `SLURM_QOS` | empty | quality of service of every job; empty: the cluster default |
| `SCRATCH_ROOT` | `/local` | node-local disk the jobs stage the environment and work on |
| `ENV_PYTHON` | `/usr/bin/python3` | the Python that builds the packed environment and runs it on the nodes |

For example: `GPU_PARTITION=gpu GPU_EXCLUDE= CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash code/run_all.sh`. `ENV_PYTHON` must be the same minor version on the login node, where the environment is built, and on the compute nodes; a job stops on a node where it is not. The reported runs used A40 GPUs; on another GPU model each seed gives different numbers, which are compared with the reported seed intervals.


## What each result comes from

- `results/runs/<run>/result.json` and `scores.npz`: `fedskew/train_pn2021.py`, one line of `hpc/runs_unseen.txt`.
- `results/unseen_no_labels.txt`: `analysis/unseen_no_labels.py`, from the `result.json` files.
- `results/unseen_loss.txt`: `analysis/unseen_loss.py`, from the `result.json` files.
- `results/label_meaning.txt`: `analysis/label_meaning.py`, from the cache.
- `results/label_physiology.txt`: `analysis/label_physiology.py`, from the cache.
- `results/data/pn2021_summary.json`: `fedskew/physionet2021.py`, with the cache.

## Layout

- `fetch_data.sh`: fetches and checks the raw set and the label tables.
- `run_all.sh`: the one command, above.
- `fedskew/paths.py`: dataset and cache folders, each movable with an environment variable.
- `fedskew/physionet2021.py`: the cache: 12 leads at 100 Hz, the first 10 s, the 26 scored classes with the challenge's equivalent codes merged, the source and the patient of every recording.
- `fedskew/models.py`: the 1-D ResNet (`ECGResNet`) and the deterministic seeding.
- `fedskew/algorithms.py`: the server aggregation shared by FedAvg, FedProx and SCAFFOLD.
- `fedskew/train_pn2021.py`: one federated run with the sources as clients, on all of them or with one source left out (`--holdout`).
- `fedskew/partial_labels.py`: FedMLP and the anchored annotation model, the label handlings `fedmlp` and `anchored` of `--labels` (negative and masked are in `fedskew/train_pn2021.py`).
- `fedskew/metrics.py`: AUROC and AUPRC.
- `analysis/`: the four analysis scripts above.
- `hpc/`: the cluster settings (`cluster.sh`), env build and staging, node-local scratch, the cache job, the training array with its run list, the analysis job.
- `tests/`: the merge of equivalent SNOMED-CT codes, the patient split and the label handlings (`python3 -m pytest -q tests`).

## License and citation

MIT (`LICENSE`). The paper is in preparation; cite this code by the paper once it is published.
