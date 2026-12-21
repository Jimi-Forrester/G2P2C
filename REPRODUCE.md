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

## 9. Comparison runs, batch B2 (`hpc/experiment.pbs`, tag `tooling-v6`)

Batch B2 runs PPO and four G2P2C conditions from **one pinned commit** on branch `fix/planning-bugs`. The baseline runs above (batch B1) are unaffected: they keep using `~/G2P2C` at `tooling-v4` with the released code unchanged, and they are the evidence for the reproduction claim. B2 exists because the released code cannot repeat a run from its seed (D20), so B1 runs cannot be paired across conditions.

Code changes relative to the released code (upstream `37f7b7e`), all in the pinned commit:
1. **Seed order (D20)**, `experiments/run_RL_agent.py`: `torch.manual_seed`, `random.seed` and `np.random.seed` are called before the agent and its networks are built, not after. This is the only change that affects every run, PPO included. With it, the same seed gives a bit-identical run (1 thread, same software).
2. **Planning-search fixes behind a switch**, `--planning_fix yes|no` (default `yes`), `agents/g2p2c/models.py`. With `yes`, the planning search clips imagined rewards to [-10, 10] (D8; released: `np.clip(reward, 10, 10)`) and draws the action and glucose-model noise once per simulated row (D10; released: one draw shared by all 50 rows). With `no`, the search is exactly as released. The switch acts only inside the planning search. Elsewhere the code keeps the released single draw: a batch's sampled values are never used outside planning, and for a single state the two forms give the same draw.
3. **Planning flags**, `agents/g2p2c` and `experiments/run_RL_agent.py`: `--use_planning` is honoured for G2P2C (the released code forces `yes`), and `--planning_model sample|mean` chooses whether the planning search uses a sampled or the mean glucose-model prediction.
4. **Diagnostics, logging only**: two new files per G2P2C run, `planning_gate_log.csv` and `planning_diag_log.csv` (section 9.4). They draw no random numbers and do not change training. The laptop test shows the released-code condition is bit-identical, with planning running, to the released code plus change 1 alone.

| Condition | Agent | Planning flags | Folder |
|---|---|---|---|
| `ppo` | PPO | (unused) | `ppo_p<id>_s<seed>` |
| `original` | G2P2C | `--use_planning yes --planning_model sample --planning_fix no` | `original_p<id>_s<seed>` |
| `fixed` | G2P2C | `--use_planning yes --planning_model sample --planning_fix yes` | `fixed_p<id>_s<seed>` |
| `ablated` | G2P2C | `--use_planning no --planning_model sample --planning_fix yes` | `ablated_p<id>_s<seed>` |
| `meanpred` | G2P2C | `--use_planning yes --planning_model mean --planning_fix yes` | `meanpred_p<id>_s<seed>` |

All other arguments are the same as for the baselines. **Pairing:** with the same seed, the four G2P2C conditions start from identical networks and produce bit-identical logs until the planning gate first opens. The gate opens when the one-step glucose-prediction RMSE averaged over workers is below 15 mg/dL; it opens at the same rollout in all four, since they are identical until then. From that rollout on, differences between them come from the planning phase.

The algorithm code is pinned to `09b8a02fa071cace4d86259454e2b1ab41023d56`: `280a27a` (seed order, `--planning_fix`, `choices=`) plus `09b8a02` (diagnostics). The flags `--use_planning` and `--planning_model` came earlier, in `94339de`; the D8/D10 fixes in `0bc539d`.

### 9.1 Setup (login node): the separate clone

The clone `~/G2P2C_exp` already exists from `tooling-v5`. Move it to the new tag:

```bash
cd ~/G2P2C_exp
git fetch --tags origin
git checkout tooling-v6
```

On a fresh account instead:

```bash
git clone https://github.com/Jimi-Forrester/G2P2C.git ~/G2P2C_exp
cd ~/G2P2C_exp
git checkout tooling-v6
```

Use the existing conda env `g2p2c` from section 2. **Do not run `hpc_setup.sh` in `~/G2P2C_exp`**: it would re-point the env's editable `simglucose` install away from `~/G2P2C`. The job script does not need it. It sets `MAIN_PATH=~/G2P2C_exp` and puts `~/G2P2C_exp/environments/simglucose` first on `PYTHONPATH`, so the code, `simglucose` and `results/` all come from this clone. Before training, it checks that this holds.

### 9.2 Dry run

```bash
cd ~/G2P2C_exp/hpc
qsub -v CONDITION=ppo,PATIENT=6,DRYRUN=1 experiment.pbs
qsub -v CONDITION=original,PATIENT=6,DRYRUN=1 experiment.pbs
```

`experiment.pbs` refuses to start if:
- `CONDITION`, `PATIENT`, `ONLY_SEEDS` or `SUFFIX` is invalid;
- `~/runs_b2.csv` has a different header;
- `~/G2P2C_exp` is not a clone, has modified tracked files, or has untracked files inside the algorithm folders;
- the algorithm code differs from the pinned commit;
- the results folder already exists;
- the Python check fails. That check covers `MAIN_PATH` as the code sees it, where `simglucose` is loaded from, and `agent`, `use_planning`, `planning_model` and `planning_fix` after `set_args`.

### 9.3 Launch

One array job (seeds 1, 2, 3) per condition and patient; 10 array jobs, 30 runs:

```bash
cd ~/G2P2C_exp/hpc
for C in ppo original fixed ablated meanpred; do
  for P in 6 22; do qsub -v CONDITION=$C,PATIENT=$P experiment.pbs; done
done
```

For seeds 1 to 5, add `-J 1-5` to each `qsub` (50 runs). Seeds 1 to 3 are never dropped. `ONLY_SEEDS` separates seeds with `+`, for example `ONLY_SEEDS=4+5`, because `qsub -v` splits values at commas. `SUFFIX` works as in section 4.

### 9.4 Outputs

- Results: `~/G2P2C_exp/results/<condition>_p<id>_s<seed><suffix>/`, with the same files as the baselines. G2P2C runs also write:
  - `planning_gate_log.csv`, one row per rollout: `rollout`, `gate_rmse` (the gate statistic), `gate_horizon_rmse`, `start_planning` (gate open), `planning_ran`. The released `planning_model_log.csv` keeps its last values while the gate is closed, so it cannot show whether planning ran; this file can.
  - `planning_diag_log.csv`, one row per rollout. Where planning ran, it records whether the search's choice of winning row depends on that row's first action. Planning can only teach through the first action, so this is the test of whether the planning update carries a signal. The columns are summarised over the planning states:
    - `mean_u`, `frac_middle_half`: mid-rank of the winner's first-step noise among the 50 rows. No selection gives 0.5 and 0.48.
    - `mean_zeff_winner`, `mean_zeff2_winner`, `sd_zeff_winner`: $z_\text{eff} = (a^* - \mu)/\sigma$ of the winning (clamped) action. These set the expected planning gradient: $\partial L/\partial\mu = -z_\text{eff}/\sigma$ and $\partial L/\partial\sigma = (1 - z_\text{eff}^2)/\sigma$. No selection gives about 0 and 1.
    - `mean_corr_R_z`, `meansq_corr_R_z`, `mean_corr_R_z2`, `meansq_corr_R_z2`: correlation across rows of the planning return with the first-step noise and with its square. With no dependence, the mean square is about $1/49 = 0.02$.
    - `mean_sd_R`: spread of the return across rows. `mean_model_sigma`: the glucose model's sigma during the search. `mean_sigma_pi`: the policy's sigma.
    - `n_identical_first_z`: states whose 50 rows had the same first action (expected for `original`, D10).
    - `dmu_*`, `dsigma_*` (signed and absolute): mean change in the policy's $\mu$ and $\sigma$ over the rollout's states. `_other` covers the PPO and auxiliary updates; `_plan` covers the planning update.
- Log: `~/logs/<condition>_p<id>_s<seed><suffix>_<jobnumber>.log`. It is appended to, like the baselines' logs. At the end it shows the settings recorded in `args.json` and, for G2P2C, a gate summary (rollouts where the gate was open and where planning ran) and the diagnostics averaged over the planning rollouts. For `ablated`, expect "planning ran: 0".
- Run table `~/runs_b2.csv`:

```
condition,agent,patient_id,seed,folder_id,job_id,head_commit,pinned_commit,use_planning,planning_model,planning_fix,node,time,event,exit_code
```

### 9.5 Status

- Superseded: `tooling-v5` (`experiment.pbs` for `fixed`, `ablated` and `meanpred` at commit `94339de`). It passed a cluster dry run on 2026-12-21 (arrays 277551 to 277557, 21 sub-jobs, all exit 0) and was never used for training.
- `tooling-v6`: code commits `280a27a` (seed order, `--planning_fix`, `choices=`) and `09b8a02` (diagnostics). Laptop tests passed (log E20):
  - with planning running, `original` is bit-identical to the released code plus the seed fix alone; the same holds for `ppo`;
  - the same seed gives a bit-identical run;
  - the four G2P2C conditions are identical until planning opens;
  - the diagnostics add no measurable time;
  - `experiment.pbs` passed a dry run for all five conditions on a laptop harness with a stub `conda`.
- **TODO:** the cluster dry run, the choice of seeds (1-3 or 1-5), and submissions.
