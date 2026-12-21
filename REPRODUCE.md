# Reproducing the G2P2C / PPO baselines and the planning experiments

Exact steps to rebuild the environment and rerun the baseline runs on Imperial's CX3 cluster.
Items marked **TODO** do not exist yet.

## Fixed facts

| Item | Value |
|---|---|
| Algorithm code | upstream RL4H/G2P2C commit `37f7b7e161e9c1e7b702c8eebdc5cc7eb4f81d70` (unmodified) |
| Agents | `ppo`, `g2p2c` |
| Subjects | `--patient_id 6` (adolescent#007) and `--patient_id 22` (adult#003) |
| Seeds | 1, 2, 3 (the seed is the PBS array index) |
| Python | 3.10.12 (conda-forge, env name `g2p2c`) |
| Job script | `hpc/baseline.pbs` at tag `tooling-v4`, sha256 `3c4f8aba40086cf80e0a08f870797eff5c6bbbd4180339ed78f7a4a3c43d80f9` |

Patient ids 6 and 22 are assumed to correspond to the paper's Adolescent6 and Adult2. The paper does not state this mapping; it is inferred from the code's index ranges (0-9 adolescent#001-#010, 10-19 child#001-#010, 20-29 adult#001-#010), the authors' notebook and README. It is to be checked against the PPO rewards in the paper's Table 4 (about 210 for Adolescent6, about 252 for Adult2). **TODO:** do that check once the PPO runs finish.

**Reproduction criterion** (fixed on 2026-12-19, before any baseline run was submitted). For each subject, the baseline counts as reproduced if both hold:
1. Our G2P2C mean total reward per evaluation simulation (pooled over the 3 seeds × 500 validation episodes, as in the paper's Table 4) lies within the paper's mean ± 1 SD: patient 6 (Adolescent6) 231.97 ± 21.85, i.e. [210.12, 253.82]; patient 22 (Adult2) 264.73 ± 18.80, i.e. [245.93, 283.53].
2. Our G2P2C mean is at least our PPO mean for that subject.

Any difference from the paper is reported and explained. The PPO check of the patient mapping (about 210 and about 252) is separate from this criterion.

## 1. Prerequisites

- An Imperial CX3 account. Log in to a CX3 login node over SSH.
- Off campus: connect through Zscaler first.
- The login node needs outbound internet access to GitHub, PyPI, download.pytorch.org and conda-forge.

## 2. Setup (login node, light work)

```bash
git clone https://github.com/Jimi-Forrester/G2P2C.git ~/G2P2C
cd ~/G2P2C
git checkout tooling-v4
bash ~/G2P2C/hpc/hpc_setup.sh
```

The repo must be at `~/G2P2C`: the scripts hard-code that path.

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
cd ~/G2P2C/hpc
qsub -v AGENT=ppo,PATIENT=6,DRYRUN=1 baseline.pbs
qsub -v AGENT=ppo,PATIENT=22,DRYRUN=1 baseline.pbs
```

`baseline.pbs` creates `~/logs` and `~/runs.csv` itself, and refuses to start if:
- `~/runs.csv` has a different header from the one below;
- tracked files in `~/G2P2C` are modified;
- there are untracked files inside the algorithm folders;
- the results folder for that run already exists (the code would delete it);
- `agents/ utils/ environments/ experiments/ requirements.txt` differ from upstream commit `37f7b7e161e9c1e7b702c8eebdc5cc7eb4f81d70`. A fork checkout is accepted only if it changes nothing there.

## 4. Launch the baselines

```bash
cd ~/G2P2C/hpc
qsub -v AGENT=ppo,PATIENT=6 baseline.pbs
qsub -v AGENT=ppo,PATIENT=22 baseline.pbs
qsub -v AGENT=g2p2c,PATIENT=6 baseline.pbs
qsub -v AGENT=g2p2c,PATIENT=22 baseline.pbs
```

Each submission is an array job with 3 sub-jobs (seeds 1, 2, 3): 12 sub-jobs in total. Each sub-job uses 1 core and 6 GB, with a walltime of 48 h. Observed run times on CX3: PPO 10.8 to 12.5 h; G2P2C 18.2 to 22.1 h for the three runs that finished within 23 h, while the other three were killed at 23 h. The original 23 h walltime was too short for G2P2C (section 8).

To rerun only some seeds, or to repeat a run into a new folder, two optional settings are available (off by default):

```bash
qsub -v AGENT=g2p2c,PATIENT=22,ONLY_SEEDS=2 baseline.pbs              # seed 2 only; sub-jobs 1 and 3 exit at once
qsub -v AGENT=g2p2c,PATIENT=6,ONLY_SEEDS=1,SUFFIX=_rerun baseline.pbs  # writes base_g2p2c_p6_s1_rerun
```

Give one seed per submission. `qsub -v` separates variables with commas, so `ONLY_SEEDS=2,3` is refused ("qsub: cannot send environment with the job", seen on CX3). The comment at the top of `baseline.pbs` at `tooling-v4` still shows `ONLY_SEEDS=2,3`; that example is wrong.

## 5. Where outputs go

- Results: `~/G2P2C/results/base_<agent>_p<id>_s<seed><suffix>/` (suffix empty unless `SUFFIX` is set), containing `checkpoints/`, `training/`, `testing/`, `code/` (`experiments/run_RL_agent.py:20-34`).
- Log: `~/logs/base_<agent>_p<id>_s<seed><suffix>_<jobnumber>.log`. The script appends to it, and each execution starts with a line `===== execution of <job id> on <node> =====`. PBS can start a sub-job a second time while the first execution is still running (seen once on CX3); the second execution then stops at the existing-folder check and its lines are added to the same log. For G2P2C the log's last lines report planning from `planning_model_log.csv`, which has one row per rollout and stays all zeros until planning first trains.
- **Caution:** starting a run with an existing `folder_id` deletes that folder first (`run_RL_agent.py:24-25`). `baseline.pbs` refuses to start in that case.

## 6. Run table `~/runs.csv`

Columns:

```
agent,patient_id,seed,folder_id,job_id,head_commit,pinned_commit,node,time,event,exit_code
```

## 7. Deviations from `requirements.txt`

| requirements.txt | Used instead | Why |
|---|---|---|
| `torch==2.2.0+cu118`, `torchvision==0.17.0+cu118`, `torchaudio==2.2.0+cu118` (via `--find-links`) | `torch==2.2.0+cpu`, `torchvision==0.17.0+cpu`, `torchaudio==2.2.0+cpu` from `https://download.pytorch.org/whl/cpu` | CPU-only nodes; same versions |
| no setuptools pin | `setuptools<81`, installed before and after the other packages | `gym==0.9.4` needs `pkg_resources`, which setuptools 81+ no longer provides |
| `simglucose==0.2.2` (from PyPI) | Installed from PyPI by the requirements step, then replaced by the bundled `environments/simglucose` in editable mode (`pip install -e`) | README setup step |

## 8. Status

Tested:
- Environment equivalence: verified on CX3 on 2026-12-19, file by file (section 2).
- `baseline.pbs` dry run: passed on CX3 on 2026-12-19 at tag `tooling-v2` (commit `279feb0`), `AGENT=ppo`, `PATIENT=6` and `PATIENT=22` (job arrays 258430 and 258431). All 6 sub-jobs: check passed against `37f7b7e`, Python 3.10.12, torch 2.2.0+cpu, numpy 1.26.3, ended with `DRYRUN set: all checks passed, not training.`
- `baseline.pbs` dry run at tag `tooling-v4` (commit `20dacc0`): passed on CX3 on 2026-12-20, `AGENT=g2p2c`. `PATIENT=6,ONLY_SEEDS=3` (array 265684): seeds 1 and 2 exited at once with "not in ONLY_SEEDS", seed 3 passed all checks. `PATIENT=6,ONLY_SEEDS=1,SUFFIX=_rerun` (265685): seed 1 passed all checks with folder `base_g2p2c_p6_s1_rerun`. `PATIENT=6,ONLY_SEEDS=1` with no suffix (265686): seed 1 refused, exit 1, because `base_g2p2c_p6_s1` exists, as intended. Each job log starts with the `=====` execution line. `~/runs.csv` unchanged.

Script versions used for our runs (the `head_commit` column of `~/runs.csv` records which one each run used):
- `tooling-v2` (commit `279feb0`, `baseline.pbs` sha256 `0abcc5f2e17498d8fb12a74183f9fc350e267001122f0a543474e0c060fa0c1c`): all 12 baseline runs submitted on 2026-12-19, walltime 23 h. 9 finished. 3 G2P2C runs were killed by the 23 h limit: `base_g2p2c_p6_s3`, `base_g2p2c_p22_s2`, `base_g2p2c_p22_s3`. Their partial folders were renamed to `killed_20261220_<folder>` and are not used.
- `tooling-v3` (commit `a0077ee`, sha256 `8f2a5da7a53cbda8e26fa65810f131960d298c2d67493693c0db6cc7bbc10361`): walltime 48 h, plus the optional `ONLY_SEEDS` and `SUFFIX` settings and the planning summary at the end of the log. Not used for any run: replaced by `tooling-v4` before the reruns.
- `tooling-v4`: `tooling-v3` plus one change, the job log is appended to instead of overwritten (section 5). Nothing that changes what a run computes: same algorithm code, same training command. Used to rerun the three killed runs from scratch with the same seed, and for one repeat run (`base_g2p2c_p6_s1_rerun`) to check whether a seeded run is bit-reproducible.

Not tested:
- The Miniforge install branch of `hpc_setup.sh` on a fresh prefix.
- A second consecutive run of `hpc_setup.sh` on an existing install.

TODO:
- **TODO:** `baseline.pbs` at `tooling-v4`: dry run, reruns and the repeat run
- **TODO:** check the patient mapping against the paper's Table 4 PPO rewards (section "Fixed facts")
- **TODO:** analysis scripts
- **TODO:** results
- **TODO:** paper figures
- **TODO:** AI-use statement

## 9. Experiment runs: planning conditions (`hpc/experiment.pbs`, tag `tooling-v5`)

These runs use G2P2C with two code changes, both on branch `fix/planning-bugs`. The baseline runs above are unaffected and keep using `~/G2P2C` at `tooling-v4`.
- `0bc539d`: fixes for the planning step. The imagined reward clip `np.clip(reward, 10, 10)` becomes `np.clip(reward, -10, 10)`. The noise of the 50 planning simulations is now drawn per simulation instead of once for the batch.
- `94339de`: `--use_planning` is honoured for G2P2C (no longer forced to `yes`), and the new option `--planning_model sample|mean` is added.

| Condition | Flags added to the baseline command | Folder |
|---|---|---|
| `fixed` | `--use_planning yes --planning_model sample` | `fixed_g2p2c_p<id>_s<seed>` |
| `ablated` | `--use_planning no --planning_model sample` | `ablated_g2p2c_p<id>_s<seed>` |
| `meanpred` | `--use_planning yes --planning_model mean` | `meanpred_g2p2c_p<id>_s<seed>` |

All other arguments are the same as for the baselines. The algorithm code is pinned to `94339defc3ecae9ecf69ce82b01f13f641a1f973`.

### 9.1 Setup (login node): a separate clone

```bash
git clone https://github.com/Jimi-Forrester/G2P2C.git ~/G2P2C_exp
cd ~/G2P2C_exp
git checkout tooling-v5
```

Use the existing conda env `g2p2c` from section 2. **Do not run `hpc_setup.sh` in `~/G2P2C_exp`**: it would re-point the env's editable `simglucose` install away from `~/G2P2C`. The job script does not need it. It sets `MAIN_PATH=~/G2P2C_exp` and puts `~/G2P2C_exp/environments/simglucose` first on `PYTHONPATH`, so the code, `simglucose` and `results/` all come from this clone. Before training, it checks that this holds.

### 9.2 Dry run

```bash
cd ~/G2P2C_exp/hpc
qsub -v CONDITION=fixed,PATIENT=6,DRYRUN=1 experiment.pbs
```

`experiment.pbs` refuses to start if:
- `CONDITION`, `PATIENT`, `ONLY_SEEDS` or `SUFFIX` is invalid;
- `~/runs_experiments.csv` has a different header;
- `~/G2P2C_exp` is not a clone, has modified tracked files, or has untracked files inside the algorithm folders;
- the algorithm code differs from `94339de`;
- the results folder already exists;
- the Python check fails. That check covers `MAIN_PATH` as the code sees it, where `simglucose` is loaded from, and `use_planning` / `planning_model` after `set_args`.

### 9.3 Launch

One array job (seeds 1, 2, 3) per condition and patient:

```bash
cd ~/G2P2C_exp/hpc
qsub -v CONDITION=fixed,PATIENT=6 experiment.pbs
qsub -v CONDITION=fixed,PATIENT=22 experiment.pbs
qsub -v CONDITION=ablated,PATIENT=6 experiment.pbs
qsub -v CONDITION=ablated,PATIENT=22 experiment.pbs
qsub -v CONDITION=meanpred,PATIENT=6 experiment.pbs
qsub -v CONDITION=meanpred,PATIENT=22 experiment.pbs
```

`ONLY_SEEDS` separates seeds with `+`, for example `ONLY_SEEDS=2+3`, because `qsub -v` splits values at commas. `SUFFIX` works as in section 4.

### 9.4 Outputs

- Results: `~/G2P2C_exp/results/<condition>_g2p2c_p<id>_s<seed><suffix>/`.
- Log: `~/logs/<condition>_g2p2c_p<id>_s<seed><suffix>_<jobnumber>.log`. It is appended to, like the baselines' logs. At the end it shows the planning settings recorded in `args.json` and the planning summary. For `ablated`, expect no non-zero rows.
- Run table `~/runs_experiments.csv`:

```
condition,agent,patient_id,seed,folder_id,job_id,head_commit,pinned_commit,use_planning,planning_model,node,time,event,exit_code
```

### 9.5 Status

- `hpc/experiment.pbs` sha256 `3903c80b31facd5aba97ee23a01acd58df3c569bcb1ace835e0d7edb98aeb358` (LF line endings).
- Tested on a laptop with a stub `conda` (not on CX3):
  - dry runs for all three conditions;
  - every refusal case;
  - two short real starts, which wrote results, `args.json` and run-table rows into the clone only.
- **TODO:** cluster dry run; submissions; whether `meanpred` is run.
