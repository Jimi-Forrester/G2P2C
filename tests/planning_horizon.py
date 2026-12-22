"""Does a better glucose model know what insulin does? Companion to tests/aux_epochs.py.

Planning imagines 6 steps (30 min) with the actor's glucose model, and can teach only through the FIRST action. For
one or more saved networks, on logged states the networks were not fitted to, this script reports:
  - open-loop error: the model is fed its own mean predictions and the doses really given, and its glucose is compared
    with the logged CGM 1 and 6 steps ahead, next to the RMSE of "no change" (predict the last reading);
  - predicted insulin effect: the change in predicted glucose (mg/dL) when only the first action moves from
    mu - sigma to mu + sigma of the policy, later doses as logged, after 1 and 6 steps. More insulin should lower it;
  - the glucose model's sigma, i.e. the noise planning adds per step when it samples.
Laptop CPU, no training, nothing written to disk.
  .venv\\Scripts\\python.exe tests\\planning_horizon.py --run-dirs <run> [<run> ...] --episode 103 --from 105 --to 108
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from agents.g2p2c.models import ActorCritic  # noqa: E402
from aux_epochs import load_samples  # noqa: E402
from planning_signal import code_provenance  # noqa: E402

T = 6


def dose(a, args):
    """Action to the insulin channel of the state, as expert_MCTS_rollout does it."""
    return (args.action_scale * torch.exp((a - 1) * 4) - args.insulin_min) * 2 / (args.insulin_max - args.insulin_min) - 1


@torch.no_grad()
def imagine(actor, args, s, acts):
    out, sig = [], []
    for i in range(T):
        _, lstm = actor.FeatureExtractor(s, torch.zeros(len(s), 1, args.n_handcrafted_features), "batch")
        m, sg, _ = actor.GlucoseModel(lstm, acts[:, i:i + 1], "batch")
        out.append(m), sig.append(sg)
        s = actor.update_state(s, m, dose(acts[:, i:i + 1], args), len(s))
    return torch.cat(out, 1), torch.cat(sig, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dirs", nargs="+", required=True)
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--from", dest="lo", type=int, required=True)
    p.add_argument("--to", dest="hi", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    run = pathlib.Path(a.run_dirs[0])
    args = argparse.Namespace(**json.load(open(run / "args.json")))
    half = (args.glucose_max - args.glucose_min) / 2
    d = load_samples(run, args)
    # sort by worker, keep time order; a window is valid if the state 5 rows later is this state shifted by 5 steps
    order = torch.argsort(d["worker"], stable=True)
    d = {k: v[order] for k, v in d.items()}
    n = len(d["y"]) - T + 1
    ok = (d["s"][T - 1:, :-(T - 1)] == d["s"][:n, T - 1:]).all(dim=2).all(dim=1) & (d["worker"][T - 1:] == d["worker"][:n])
    ok &= (d["rollout"][:n] >= a.lo) & (d["rollout"][T - 1:] <= a.hi)
    i = torch.nonzero(ok).flatten()
    s = d["s"][i]
    acts, real = (torch.stack([d[k][i + j] for j in range(T)], 1) for k in ("a", "y"))
    rmse = lambda x, j: half * float(((x - real[:, j]) ** 2).mean().sqrt())
    print(f"code: {code_provenance()} | {len(i)} windows of {T} steps, rollouts {a.lo}-{a.hi}")
    print(f"'no change' RMSE: 5 min {rmse(s[:, -1, 0], 0):.2f}, 30 min {rmse(s[:, -1, 0], T - 1):.2f} mg/dL")
    print(f"{'networks':<12}{'RMSE 5min':>10}{'RMSE 30min':>11}{'sigma':>7}{'effect 5min':>12}{'effect 30min':>13}{'% lower, 30min':>15}")
    for r in a.run_dirs:
        c = pathlib.Path(r) / "checkpoints"
        policy = ActorCritic(args, True, str(c / f"episode_{a.episode}_Actor.pth"), str(c / f"episode_{a.episode}_Critic.pth"), "cpu")
        A = policy.Actor
        pred, sig = imagine(A, args, s, acts)
        with torch.no_grad():
            mu, sg = A.policy_mean_std(s, torch.zeros(len(s), 1, args.n_handcrafted_features))
        ends = []
        for sign in (-1, 1):
            x = acts.clone()
            x[:, 0:1] = torch.clamp(mu + sign * sg, -1, 1)
            ends.append(imagine(A, args, s, x)[0])
        eff = half * (ends[1] - ends[0])
        print(f"{pathlib.Path(r).name:<12}{rmse(pred[:, 0], 0):>10.2f}{rmse(pred[:, -1], T - 1):>11.2f}{half * float(sig.mean()):>7.2f}"
              f"{float(eff[:, 0].mean()):>12.3f}{float(eff[:, -1].mean()):>13.3f}{100 * float((eff[:, -1] < 0).float().mean()):>15.1f}")


if __name__ == "__main__":
    main()
