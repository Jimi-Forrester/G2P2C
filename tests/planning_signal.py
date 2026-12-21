"""Winner's-noise test: does the planning search actually select on the first action?

Background (BUGS.md D10). The planning target is the first action of the winning row,
a* = mu + sigma * z0[i*], where every row starts from the same real state s_t (same mu, sigma).
The planning loss -log pi(a* | s_t) has zero expected gradient exactly when the choice of the
winning row i* is independent of the rows' first-step noise z0. So planning teaches something
only if the WINNER's first action is not just a random one of the 50.

Test, clip-robust: for each real state, rank the winner's first action among the 50 first actions
(mid-rank u in (0, 1)). With no selection on the first action, the winner is a random row, so
  - mean of u = 0.5             (location: planning would not move mu), and
  - P(winner in middle half)    = its no-selection value (about 0.5) (spread: would not move sigma).
Departure from either = selection on the first action = a learning signal, with its direction.
States where all 50 first actions are identical (D10 present) are counted as "no choice".

What it runs: the checked-out model code (agents/g2p2c), with trained weights loaded from a run's
checkpoint (torch.load of the saved modules; their methods come from the checked-out code), on real
states rebuilt from that run's training logs. Laptop CPU, no training, nothing written to disk.

Run directory layout (as the code writes it; copy it down from the cluster if needed):
  <run-dir>/args.json, <run-dir>/checkpoints/episode_<N>_Actor.pth and _Critic.pth,
  <run-dir>/training/data/logs_worker_<w>.csv

Usage, from the repo root:
  .venv\\Scripts\\python.exe tests\\planning_signal.py --run-dir results\\<run> [--episode N] [--n-states 2000]
"""
import argparse
import glob
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.g2p2c.models import ActorCritic  # noqa: E402
from utils import core  # noqa: E402

TOL = 1e-6
P_SIGNAL = 1e-3   # two-sided p-value below which a departure counts as a detected signal


def p_two_sided(z):
    return math.erfc(abs(z) / math.sqrt(2))


def code_provenance():
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "agents"], capture_output=True, text=True).stdout.strip()
        return f"git HEAD {head or '?'}" + (" (agents/ has uncommitted changes)" if dirty else "")
    except OSError:
        return "git not available"


def latest_episode(ckpt_dir):
    eps = []
    for f in glob.glob(os.path.join(ckpt_dir, "episode_*_Actor.pth")):
        m = re.search(r"episode_(\d+)_Actor\.pth$", f)
        if m and os.path.exists(os.path.join(ckpt_dir, f"episode_{m.group(1)}_Critic.pth")):
            eps.append(int(m.group(1)))
    if not eps:
        sys.exit(f"No episode_<N>_Actor.pth / _Critic.pth pairs in {ckpt_dir}")
    return max(eps)


def load_worker_logs(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "logs_worker_*.csv")))
    if not files:
        sys.exit(f"No logs_worker_*.csv in {data_dir}")
    out = []
    for f in files:
        df = pd.read_csv(f, usecols=["epi", "t", "cgm", "ins", "rew"])
        df["row"] = np.arange(len(df))   # position in the worker's log, about the worker's step count
        out.append(df)
    return out


def candidate_states(logs, args, lo, hi):
    """Real states s_t (12 x 2, scaled as utils/statespace.py does) at log rows lo <= row < hi whose
    previous 11 rows are consecutive steps of the same episode."""
    H = args.feature_history
    states = []
    for df in logs:
        epi, t = df["epi"].to_numpy(), df["t"].to_numpy()
        cgm = core.linear_scaling(x=df["cgm"].to_numpy(), x_min=args.glucose_min, x_max=args.glucose_max)
        ins = core.linear_scaling(x=df["ins"].to_numpy(), x_min=args.insulin_min, x_max=args.insulin_max)
        for r in range(max(lo, H - 1), min(hi, len(df))):
            a = r - H + 1
            if epi[a] == epi[r] and t[r] - t[a] == H - 1:
                states.append(np.stack([cgm[a:r + 1], ins[a:r + 1]], axis=1).astype(np.float32))
    return states


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--episode", type=int, default=None, help="checkpoint rollout N (default: latest)")
    p.add_argument("--n-states", type=int, default=2000)
    p.add_argument("--window", type=int, default=10, help="take states from the last W rollouts up to N")
    p.add_argument("--sigma-r", type=float, default=None, help="override the reward sd used by planning")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    run = pathlib.Path(a.run_dir)
    args = argparse.Namespace(**json.load(open(run / "args.json")))
    N_SIM = args.n_planning_simulations
    ep = a.episode if a.episode is not None else latest_episode(run / "checkpoints")
    print(f"code: {code_provenance()} | torch {torch.__version__}")
    print(f"run: {run} | checkpoint: episode {ep} | n_planning_simulations {N_SIM}, planning_n_step {args.planning_n_step}")

    policy = ActorCritic(args, True, str(run / "checkpoints" / f"episode_{ep}_Actor.pth"),
                         str(run / "checkpoints" / f"episode_{ep}_Critic.pth"), "cpu")
    actor = policy.Actor

    logs = load_worker_logs(run / "training" / "data")
    upto = args.n_step * (ep + 1) if hasattr(args, "n_step") else 256 * (ep + 1)
    rews = np.concatenate([df["rew"].to_numpy()[df["row"].to_numpy() < upto] for df in logs])
    r_bar, sigma_r = float(rews.mean()), float(rews.std())
    if a.sigma_r is not None:
        sigma_r = a.sigma_r
    print(f"reward statistics up to rollout {ep} ({len(rews)} logged steps): r_bar {r_bar:.4f}, sigma_r {sigma_r:.4f}"
          f"{' (overridden)' if a.sigma_r is not None else ''}")

    steps = upto // (ep + 1)
    lo, hi = steps * max(0, ep + 1 - a.window), upto
    pool = candidate_states(logs, args, lo, hi)
    if not pool:
        sys.exit("No usable states in the chosen window.")
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(len(pool), size=min(a.n_states, len(pool)), replace=False)
    print(f"states: {len(pick)} drawn at random from {len(pool)} real states in log rows {lo}-{hi - 1} per worker "
          f"(about rollouts {max(0, ep + 1 - a.window)}-{ep})\n")

    torch.manual_seed(a.seed)
    feat = torch.zeros(N_SIM, 1, args.n_handcrafted_features)
    u_list, mid_list, z_list, clipped, no_choice, d11_diff, idx0 = [], [], [], 0, 0, 0, 0
    mu_bad = 0
    t0 = time.time()
    with torch.no_grad():
        for k, j in enumerate(pick):
            s = torch.tensor(pool[j]).unsqueeze(0).repeat(N_SIM, 1, 1)
            first_a, mu, sig, term_s, term_f, Gt = actor.expert_search(s, feat.clone(), np.array(sigma_r ** 2), mode="batch")
            v, _, _ = policy.evaluate_critic(term_s, term_f, action=None, cgm_pred=False)
            ret = Gt + v.unsqueeze(1) * (args.gamma ** args.planning_n_step)
            i_star = int(torch.max(ret, 0)[1][0])
            alt = int(torch.max(sigma_r * Gt + v.unsqueeze(1), 0)[1][0])   # D11-consistent ranking (exact unless a reward hit the clip)
            d11_diff += int(alt != i_star)
            idx0 += int(i_star == 0)
            fa = first_a.squeeze(1).double()
            if float(mu.max() - mu.min()) > TOL or float(sig.max() - sig.min()) > TOL:
                mu_bad += 1
            if float(fa.max() - fa.min()) < TOL:
                no_choice += 1
                continue
            w = fa[i_star]
            less, equal = int((fa < w - 1e-9).sum()), int((fa.sub(w).abs() <= 1e-9).sum())
            u = (less + 0.5 * equal) / N_SIM                     # mid-rank in (0, 1)
            u_list.append(u)
            mid_list.append(abs(u - 0.5) < 0.25)
            if abs(float(w)) < 1:
                z_list.append(float((w - mu[i_star, 0]) / sig[i_star, 0]))
            else:
                clipped += 1
            if (k + 1) % 250 == 0:
                print(f"  {k + 1}/{len(pick)} states, {time.time() - t0:.0f} s")

    n_used = len(u_list)
    print(f"\nplanning calls: {len(pick)} | no choice (all 50 first actions identical, D10 present): {no_choice} | "
          f"used: {n_used} | argmax = row 0 in {idx0}")
    if mu_bad:
        print(f"WARNING: {mu_bad} calls had different mu/sigma across rows at step 0 (rows should share s_t)")
    if n_used == 0:
        print("\nRESULT: NO CHOICE. Every planning call had 50 identical first actions, so a* is a policy sample and the"
              " expected planning gradient is zero (D10).")
        return

    u = np.array(u_list)
    # No-selection reference for the middle-half fraction: winner's rank uniform on 1..N_SIM.
    ranks = (np.arange(1, N_SIM + 1) - 0.5) / N_SIM
    p_mid0 = float(np.mean(np.abs(ranks - 0.5) < 0.25))
    var_u0 = float(np.var(ranks))
    z_loc = (u.mean() - 0.5) / math.sqrt(var_u0 / n_used)
    mid = float(np.mean(mid_list))
    z_spr = (mid - p_mid0) / math.sqrt(p_mid0 * (1 - p_mid0) / n_used)
    p_loc, p_spr = p_two_sided(z_loc), p_two_sided(z_spr)

    print("\nWinner's first action, ranked among the 50 first actions of the same planning call:")
    print(f"  location: mean rank u = {u.mean():.4f} (no selection: 0.5000), z = {z_loc:+.2f}, p = {p_loc:.2g}"
          f"  -> planning pushes mu {'up' if u.mean() > 0.5 else 'down'}" + ("" if p_loc < P_SIGNAL else " (not significant)"))
    print(f"  spread:   winner in middle half = {mid:.4f} (no selection: {p_mid0:.4f}), z = {z_spr:+.2f}, p = {p_spr:.2g}"
          f"  -> planning pushes sigma {'down' if mid > p_mid0 else 'up'}" + ("" if p_spr < P_SIGNAL else " (not significant)"))
    if z_list:
        zz = np.array(z_list)
        print(f"  INFO winner's noise z* = (a* - mu) / sigma, {len(zz)} unclipped winners ({clipped} clipped at +-1): "
              f"mean {zz.mean():+.3f} (no selection: 0), mean square {np.mean(zz ** 2):.3f} (no selection: 1; clipping lowers it)")
    print(f"  INFO D11: the consistent ranking (sigma_r * Gt + V) picks a different row in {d11_diff}/{len(pick)} calls "
          f"({100 * d11_diff / len(pick):.1f}%)")

    signal = min(p_loc, p_spr) < P_SIGNAL
    print(f"\nRESULT: {'SIGNAL DETECTED' if signal else 'NO SIGNAL DETECTED'} "
          f"(threshold p < {P_SIGNAL:g} on either statistic; {n_used} planning calls)")


if __name__ == "__main__":
    main()
