"""How many epochs is the auxiliary phase worth? An offline test on saved networks, no training run.

The auxiliary phase (train_aux in agents/g2p2c/g2p2c.py) fits the glucose model by maximum likelihood and holds the
policy and value in place with two weak penalties (weight 0.01). As released only the first of its 5 epochs does
anything (BUGS.md D9). This script loads a run's saved networks, rebuilds the auxiliary buffer from the run's own
training logs, and calls the checked-out train_aux itself (--aux_fix yes, so every epoch runs), measuring after
every epoch on data the networks have not been fitted to:
  - glucose prediction: negative log-likelihood (NLL, the trained loss) and RMSE in mg/dL, against the RMSE of
    "no change" (predict the last CGM reading);
  - the planning gate's statistic: RMSE of the SAMPLED prediction (planning opens below 15 mg/dL);
  - policy drift caused by the auxiliary phase: KL(before || after) and the change in mu and in the insulin dose.

Modes:
  curve  one auxiliary call of --epochs epochs, from the networks saved after rollout --episode. Buffer = the last
         25,000 samples up to rollout k+1, as in the run's next auxiliary call; held out = rollouts k+2 to k+5.
  seq    auxiliary calls over successive rollouts --start to --stop, each with --epochs epochs, the buffer sliding as
         in training. After each call the NEXT rollout is predicted. --init random starts from new networks.
         No PPO or planning updates are made: the data come from the logged run, whatever these networks do.
Check, run first: the rebuilt states, passed through the saved policy, must give back the mu, sigma and value that
the run logged for rollout k+1 (skipped with --init random).

Limits: the optimiser state is not saved, so the auxiliary Adam starts fresh; the first 12 steps of each episode are
dropped (calibration readings are not logged). A lower prediction error is not evidence of better glucose control.

Laptop CPU, 1 thread. Writes one CSV to --out; the agent's own log files go to a temporary folder.
  .venv\\Scripts\\python.exe tests\\aux_epochs.py curve --run-dir results\\<run> --episode 103 --epochs 50 --out <file.csv>
"""
import argparse
import contextlib
import glob
import io
import json
import math
import pathlib
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from agents.g2p2c.g2p2c import G2P2C  # noqa: E402
from planning_signal import code_provenance  # noqa: E402
from utils import core  # noqa: E402


def load_samples(run, args):
    """Every (state, action, next CGM) the run logged, with its rollout number. A worker logs one row per step, in
    order, so row // n_step is the rollout. Action a is recovered from the dose: ins = scale * exp(4 (a - 1))."""
    H, parts = args.feature_history, []
    files = sorted(glob.glob(str(run / "training" / "data" / "logs_worker_*.csv")))
    if len(files) != args.n_training_workers:
        sys.exit(f"Expected {args.n_training_workers} worker logs in {run}, found {len(files)}")
    for w, f in enumerate(files):
        df = pd.read_csv(f, usecols=["epi", "t", "cgm", "ins", "mu", "sigma", "state_val"]).astype(np.float64)
        cgm = core.linear_scaling(df["cgm"].to_numpy(), args.glucose_min, args.glucose_max)
        ins = core.linear_scaling(df["ins"].to_numpy(), args.insulin_min, args.insulin_max)
        epi, t = df["epi"].to_numpy(), df["t"].to_numpy()
        r = np.arange(H, len(df))
        r = r[(epi[r - H] == epi[r]) & (t[r] - t[r - H] == H)]       # the 12 steps before r are in the same episode
        idx = r[:, None] + np.arange(-H, 0)[None, :]
        parts.append(dict(
            s=np.stack([cgm[idx], ins[idx]], axis=2),
            a=np.clip(1 + np.log(df["ins"].to_numpy()[r] / args.action_scale) / 4, -1, 1),
            y=cgm[r], rollout=r // args.n_step, worker=np.full(len(r), w),
            mu=df["mu"].to_numpy()[r], sigma=df["sigma"].to_numpy()[r], v=df["state_val"].to_numpy()[r]))
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(d["rollout"], kind="stable")
    return {k: torch.as_tensor(v[order], dtype=torch.int64 if k in ("rollout", "worker") else torch.float32)
            for k, v in d.items()}


def subset(d, lo, hi):
    m = (d["rollout"] >= lo) & (d["rollout"] <= hi)
    return {k: v[m] for k, v in d.items()}


def fill_buffer(agent, d, upto):
    m = torch.nonzero(d["rollout"] <= upto).flatten()[-agent.AuxiliaryBuffer.size:]
    if len(m) < agent.AuxiliaryBuffer.size:
        return False
    b = agent.AuxiliaryBuffer
    b.old_states, b.actions, b.cgm_target = d["s"][m], d["a"][m].view(-1, 1), d["y"][m].view(-1, 1)
    b.handcraft_feat, b.buffer_filled = torch.zeros(b.size, 1, agent.n_handcrafted_features), True
    return True


@torch.no_grad()
def forward(agent, d):
    feat = torch.zeros(len(d["y"]), 1, agent.n_handcrafted_features)
    A, C, a = agent.policy.Actor, agent.policy.Critic, d["a"].view(-1, 1)
    ext, lstm = A.FeatureExtractor(d["s"], feat, "batch")
    mu, sigma = A.ActionModule.mean_std(ext)
    gm, gs, _ = A.GlucoseModel(lstm, a, "batch")
    v, cm, cs, _ = C(d["s"], feat, a, cgm_pred=True, mode="batch")
    return {k: x.flatten() for k, x in dict(mu=mu, sigma=sigma, gm=gm, gs=gs, v=v, cm=cm, cs=cs).items()}


def measure(agent, d, before, args):
    """before: the policy's mu and sigma on the same states at the reference point (None = no drift reported)."""
    o, half = forward(agent, d), (args.glucose_max - args.glucose_min) / 2
    nll = lambda m, s: float(-torch.distributions.Normal(m, s).log_prob(d["y"]).mean())
    mse = float(((o["gm"] - d["y"]) ** 2).mean())
    row = dict(actor_nll=nll(o["gm"], o["gs"]), critic_nll=nll(o["cm"], o["cs"]),
               actor_rmse=half * math.sqrt(mse), critic_rmse=half * float(((o["cm"] - d["y"]) ** 2).mean().sqrt()),
               gate_rmse=half * math.sqrt(mse + float((o["gs"] ** 2).mean())),
               bias=half * float((o["gm"] - d["y"]).mean()), model_sigma=half * float(o["gs"].mean()))
    if before is not None:
        p, q = (torch.distributions.Normal(x["mu"], x["sigma"]) for x in (before, o))
        dmu = o["mu"] - before["mu"]
        row.update(kl=float(torch.distributions.kl_divergence(p, q).mean()), dmu=float(dmu.mean()),
                   absdmu=float(dmu.abs().mean()), dsigma=float((o["sigma"] - before["sigma"]).mean()),
                   dose_ratio=float(torch.exp(4 * dmu).median()))
    return row


def build_agent(run, args, episode, tmp):
    args.aux_fix, args.experiment_dir, args.verbose = "yes", tmp, False
    paths = [str(run / "checkpoints" / f"episode_{episode}_{n}.pth") for n in ("Actor", "Critic")] if episode is not None else ["", ""]
    return G2P2C(args, "cpu", episode is not None, *paths)


def call_train_aux(agent, epochs, after_epoch=None):
    """The checked-out train_aux, unmodified. The actor's optimiser takes the last step of each minibatch, so counting
    its steps finds the end of each epoch. Measuring draws nothing that training uses: the only draw that matters,
    the buffer shuffle, is made before the first step."""
    agent.aux_iterations = epochs
    per_epoch = math.ceil(agent.AuxiliaryBuffer.size / agent.aux_batch_size)
    count, step = [0], agent.optimizer_aux_pi.step

    def counted(*a, **k):
        out = step(*a, **k)
        count[0] += 1
        if after_epoch and count[0] % per_epoch == 0:
            after_epoch(count[0] // per_epoch)
        return out
    agent.optimizer_aux_pi.step = counted
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            agent.train_aux()
    finally:
        agent.optimizer_aux_pi.step = step
    if count[0] != epochs * per_epoch:
        sys.exit(f"train_aux made {count[0]} updates, expected {epochs * per_epoch}: is the D9 fix in the checked-out code?")
    return count[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["curve", "seq"])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--episode", type=int, default=None, help="load the networks saved after this rollout")
    p.add_argument("--init", choices=["checkpoint", "random"], default="checkpoint")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--start", type=int, default=None, help="seq: first rollout with an auxiliary call")
    p.add_argument("--stop", type=int, default=None, help="seq: last rollout with an auxiliary call")
    p.add_argument("--holdout", type=int, default=4, help="curve: number of later rollouts held out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-at", type=int, nargs="*", default=[], help="curve: save the networks after these epochs")
    p.add_argument("--save-dir", default=None, help="curve: folder for them, one run folder e<epoch> each")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if (a.init == "checkpoint") != (a.episode is not None):
        sys.exit("Give --episode, or --init random without --episode.")

    run = pathlib.Path(a.run_dir)
    args = argparse.Namespace(**json.load(open(run / "args.json")))
    half = (args.glucose_max - args.glucose_min) / 2
    d, t0, rows = load_samples(run, args), time.time(), []
    print(f"code: {code_provenance()} | torch {torch.__version__} | {run.name} episode {a.episode} | {a.mode}, {a.epochs} epochs, seed {a.seed}")

    with tempfile.TemporaryDirectory() as tmp:
        agent = build_agent(run, args, a.episode, tmp)
        k = a.episode
        if k is not None:
            nxt = subset(d, k + 1, k + 1)
            if len(nxt["y"]):
                o = forward(agent, nxt)
                err = {n: float((o[n] - nxt[n]).abs().max()) for n in ("mu", "sigma", "v")}
                ok = max(err.values()) < 1e-3
                print(f"[check] rebuilt states vs the run's logged policy, rollout {k + 1}, {len(nxt['y'])} samples: max abs difference "
                      + ", ".join(f"{n} {e:.1e}" for n, e in err.items()) + f" -> {'PASS' if ok else 'FAIL'}")
                if not ok:
                    sys.exit("The rebuilt states do not reproduce the logged policy. Stopping.")

        naive = lambda x: half * float(((x["s"][:, -1, 0] - x["y"]) ** 2).mean().sqrt())
        if a.mode == "curve":
            held = subset(d, k + 2, k + 1 + a.holdout)
            if not len(held["y"]):
                sys.exit(f"No logged rollouts after {k + 1} to hold out.")
            fill_buffer(agent, d, k + 1)
            b = agent.AuxiliaryBuffer
            train = dict(s=b.old_states, a=b.actions.flatten(), y=b.cgm_target.flatten())
            before = forward(agent, held)

            def record(epoch):
                rows.append(dict(epoch=epoch, **{f"train_{n}": x for n, x in measure(agent, train, None, args).items()},
                                 **measure(agent, held, before, args)))
                if epoch in a.save_at:                   # laid out like a run, so tests/planning_*.py can read it
                    dst = pathlib.Path(a.save_dir) / f"e{epoch}"
                    (dst / "checkpoints").mkdir(parents=True, exist_ok=True)
                    shutil.copytree(run / "training" / "data", dst / "training" / "data", dirs_exist_ok=True)
                    shutil.copy(run / "args.json", dst / "args.json")
                    for n in ("Actor", "Critic"):
                        torch.save(getattr(agent.policy, n), dst / "checkpoints" / f"episode_{k}_{n}.pth")
            record(0)
            n = call_train_aux(agent, a.epochs, record)
            print(f"{n} updates; train {len(train['y'])} samples, held out {len(held['y'])} (rollouts {k + 2}-{k + 1 + a.holdout}); "
                  f"'no change' RMSE on held-out {naive(held):.2f} mg/dL")
        else:
            for j in range(a.start, a.stop + 1):
                nxt = subset(d, j + 1, j + 1)
                if not len(nxt["y"]) or not fill_buffer(agent, d, j):
                    continue
                before = forward(agent, nxt)
                call_train_aux(agent, a.epochs)
                rows.append(dict(rollout=j, epochs=a.epochs, seed=a.seed, naive_rmse=naive(nxt), **measure(agent, nxt, before, args)))

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4g}".format):
        print(df.iloc[sorted(set(np.unique(np.geomspace(1, len(df), 14).astype(int)) - 1))].to_string(index=False))
    print(f"wrote {a.out} | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
