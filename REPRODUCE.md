# Reproducing the G2P2C / PPO baselines

Exact steps to rebuild the environment and rerun the baseline runs on Imperial's CX3 cluster.
Items marked **TODO** do not exist yet.

## Fixed facts

| Item | Value |
|---|---|
| Algorithm code | upstream RL4H/G2P2C commit `37f7b7e161e9c1e7b702c8eebdc5cc7eb4f81d70` (unmodified) |
| Agents | `ppo`, `g2p2c` |
| Patient | `--patient_id 0` |
| Seeds | 1, 2, 3 |
| Python | 3.10.12 (conda-forge, env name `g2p2c`) |

## 1. Prerequisites

- An Imperial CX3 account. Log in to a CX3 login node over SSH.
- Off campus: connect through Zscaler first.
- The login node needs outbound internet access to GitHub, PyPI, download.pytorch.org and conda-forge.

## 2. Setup (login node, light work)

```bash
git clone https://github.com/Jimi-Forrester/G2P2C.git ~/G2P2C
bash ~/G2P2C/hpc/hpc_setup.sh
```

The script:
- installs Miniforge to `~/miniforge3` if it is missing;
- creates the conda env `g2p2c` (Python 3.10.12);
- checks that `agents/ utils/ environments/ experiments/ requirements.txt` are identical to commit `37f7b7e`;
- installs the packages;
- writes `~/G2P2C/.env` (`MAIN_PATH=$HOME/G2P2C`).

It records what it installed in `~/G2P2C/env/`: `hpc_pip_freeze.txt`, `g2p2c_conda_env.yml`, `conda_explicit.txt` and `versions.txt`. It is safe to rerun, never deletes anything, and trains nothing.

`hpc/reference/` holds the package lists captured from the original cluster install on 2026-12-19: `conda_explicit.txt`, `hpc_pip_freeze_all.txt` and `capture_info.txt`. The script builds the conda env from the exact package URLs in `conda_explicit.txt` and pins every pip package to `hpc_pip_freeze_all.txt`. It stops with an error if the finished env differs, and prints `MATCH` if it doesn't.

Verified on CX3 on 2026-12-19. The script built a second env (`ENV_NAME=g2p2c_verify`) alongside the original, and the two were compared file by file:
- 35,850 files in each, none missing from or extra in either;
- 35,571 byte-identical;
- the rest differ only in the env's install path, which conda and pip write into scripts, binaries and `RECORD` metadata. Conda's own install records list every one of the binaries involved as files it rewrites this way;
- the only other difference is a leftover conda record of setuptools 84.0.0 in the original env. Pip had already replaced setuptools with 80.10.2 in both envs, and those files are identical.

## 3. Dry run

```bash
cd ~/G2P2C
qsub -v AGENT=ppo,DRYRUN=1 baseline.pbs
```

**TODO:** `baseline.pbs` is not in this repository yet. Describe what the dry run does and what a passing dry run looks like.

## 4. Launch the baselines

```bash
cd ~/G2P2C
qsub -v AGENT=ppo baseline.pbs
qsub -v AGENT=g2p2c baseline.pbs
```

## 5. Where outputs go

- Each run writes to `$MAIN_PATH/results/<folder_id>/`: `checkpoints/`, `training/`, `testing/`, `code/` (`experiments/run_RL_agent.py:20-34`).
- **Caution:** starting a run with an existing `folder_id` deletes that folder first (`run_RL_agent.py:24-25`).
- **TODO:** the `folder_id` naming used by `baseline.pbs`, and where job logs are written.

## 6. Run table `~/runs.csv`

**TODO:** list the columns written by `baseline.pbs`.

## 7. Deviations from `requirements.txt`

| requirements.txt | Used instead | Why |
|---|---|---|
| `torch==2.2.0+cu118`, `torchvision==0.17.0+cu118`, `torchaudio==2.2.0+cu118` (via `--find-links`) | `torch==2.2.0+cpu`, `torchvision==0.17.0+cpu`, `torchaudio==2.2.0+cpu` from `https://download.pytorch.org/whl/cpu` | CPU-only nodes; same versions |
| no setuptools pin | `setuptools<81`, installed before and after the other packages | `gym==0.9.4` needs `pkg_resources`, which setuptools 81+ no longer provides |
| `simglucose==0.2.2` (from PyPI) | Installed from PyPI by the requirements step, then replaced by the bundled `environments/simglucose` in editable mode (`pip install -e`) | README setup step |

## 8. Not done yet

- **TODO:** analysis scripts
- **TODO:** results
- **TODO:** paper figures
- **TODO:** AI-use statement
