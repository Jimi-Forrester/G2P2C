"""Which source of randomness decides the winning planning row?

Follow-up to tests/planning_signal.py (REPRODUCIBILITY_LOG.md E13), which found that the winner's
first action is indistinguishable from a random one of the 50. Planning can only teach the policy
through the FIRST action (the loss is -log pi(a* | s_t)), so this script asks why the first action
does not decide the winner.

An imagined row's planning return is R = sum_k r_k / sigma_r + V(s_{t+6}); it depends on three
sources of noise:
  first  - the first-action noise z_a[0]             (the only one planning can learn from)
  later  - the later-action noise z_a[1..5]
  model  - the glucose-model noise z_g[0..5]
The script re-implements the planning rollout of agents/g2p2c/models.py (expert_MCTS_rollout) with
the noise passed in explicitly, after checking that, with the same random draws, it reproduces the
checked-out code's own rollout exactly. Then, for each real state:

  1. Source alone: let only one source differ between rows (the others are one shared draw, repeated
     with --shared-draws different draws) and measure the spread (variance) of R across rows, as a
     share of the spread with all noise independent (as in the code).
  2. Dependence on the first-step noise, with all noise independent: across rows, the correlation of R
     with z (moves mu) and with z^2 (moves sigma). These are the two terms of the expected planning
     gradient in the D10 derivation. With no dependence, each squared correlation averages 1/(N-1).
  3. Which term spreads R: the imagined rewards or the critic value of the end state.

Laptop CPU, no training, nothing written to disk. Same run-directory layout as planning_signal.py.
Usage, from the repo root:
  .venv\\Scripts\\python.exe tests\\planning_sources.py --run-dir results\\<run> [--episode N]
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from agents.g2p2c import models as M  # noqa: E402
from agents.g2p2c.models import ActorCritic  # noqa: E402
from planning_signal import candidate_states, code_provenance, latest_episode, load_worker_logs  # noqa: E402

STD = torch.distributions.Normal(0.0, 1.0)


def rollout(actor, args, s, feat, z_a, z_g, sigma_r2):
    """Mirror of ActorNetwork.expert_MCTS_rollout with explicit noise z_a, z_g of shape (n_step, N, 1).
    Returns first action, first mu/sigma, end state, end feat, summed scaled reward (N, 1)."""
    N = s.shape[0]
    s, feat = s.clone(), feat.clone()
    cum = 0
    first = None
    for i in range(args.planning_n_step):
        es, lo = actor.FeatureExtractor.forward(s, feat, "batch")
        es, lo = es.detach(), lo.detach()
        with torch.random.fork_rng():            # the modules draw their own noise: keep it from moving our RNG
            mu, sigma, _, _ = actor.ActionModule.forward(es)
        action = torch.clamp(mu + sigma * z_a[i], -1, 1)
        if i == 0:
            first = (action, mu, sigma)
        with torch.random.fork_rng():
            g_mu, g_sigma, _ = actor.GlucoseModel.forward(lo, action, "batch")
        cgm = torch.clamp(g_mu + g_sigma * z_g[i], -1, 1)
        bg = M.core.inverse_linear_scaling(y=cgm.detach().cpu().numpy(), x_min=args.glucose_min, x_max=args.glucose_max)
        r = np.array([[M.composite_reward(args, state=x, reward=None)] for x in bg])
        r = np.clip(r / math.sqrt(sigma_r2 + 1e-8), -10, 10)    # as the fixed code (D8 fix)
        cum = cum + r * (args.gamma ** i)
        a = action.detach()
        pump = args.action_scale * torch.exp((a - 1) * 4)
        a = M.core.linear_scaling(x=pump, x_min=args.insulin_min, x_max=args.insulin_max)
        s = actor.update_state(s, cgm.detach(), a, N)
        feat[0] += 1
    return first[0], first[1], first[2], s, feat, torch.as_tensor(cum, dtype=torch.float32)


def planning_return(policy, args, s, feat, z_a, z_g, sigma_r2):
    fa, mu, sig, es, ef, G = rollout(policy.Actor, args, s, feat, z_a, z_g, sigma_r2)
    v, _, _ = policy.evaluate_critic(es, ef, action=None, cgm_pred=False)
    term = v.unsqueeze(1) * (args.gamma ** args.planning_n_step)
    return (G + term).squeeze(1), G.squeeze(1), term.squeeze(1), fa.squeeze(1)


def mirror_check(policy, args, states, sigma_r2, n_sim):
    """Same seed: the code's own expert_search versus our rollout with the noise drawn in the code's order."""
    worst = 0.0
    for j, st in enumerate(states):
        s = torch.tensor(st).unsqueeze(0).repeat(n_sim, 1, 1)
        feat = torch.zeros(n_sim, 1, args.n_handcrafted_features)
        torch.manual_seed(1000 + j)
        fa_c, _, _, es_c, _, G_c = policy.Actor.expert_search(s.clone(), feat.clone(), np.array(sigma_r2), mode="batch")
        torch.manual_seed(1000 + j)
        z_a, z_g = [], []
        for _ in range(args.planning_n_step):                   # code order: action noise, then glucose noise
            z_a.append(STD.sample((n_sim, 1)))
            z_g.append(STD.sample((n_sim, 1)))
        fa_m, _, _, es_m, _, G_m = rollout(policy.Actor, args, s, feat, z_a, z_g, sigma_r2)
        worst = max(worst, float((fa_c - fa_m).abs().max()), float((G_c - G_m).abs().max()),
                    float((es_c - es_m).abs().max()))
    return worst


MODEL_NOISE = True   # --model-noise mean sets it False: the glucose model returns its mean (z_g = 0 in every row)


def noise(source, n_step, N, rng_shared):
    """Noise for one experiment: 'all' = independent everywhere; otherwise only `source` differs between rows."""
    za = STD.sample((n_step, N, 1))
    zg = STD.sample((n_step, N, 1)) if MODEL_NOISE else torch.zeros(n_step, N, 1)
    if source == "all":
        return za, zg
    sa = rng_shared.sample((n_step, 1, 1)).expand(n_step, N, 1).clone()
    sg = rng_shared.sample((n_step, 1, 1)).expand(n_step, N, 1).clone() if MODEL_NOISE else torch.zeros(n_step, N, 1)
    if source == "first":
        sa[0] = za[0]
        return sa, sg
    if source == "later":
        sa[1:] = za[1:]
        return sa, sg
    if source == "model":
        return sa, zg
    raise ValueError(source)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--episode", type=int, default=None)
    p.add_argument("--n-states", type=int, default=200)
    p.add_argument("--rows", type=int, default=200, help="rows per experiment (planning uses 50; more = sharper estimates)")
    p.add_argument("--shared-draws", type=int, default=3)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-noise", choices=["sample", "mean"], default="sample",
                   help="sample = as the code; mean = counterfactual: glucose model gives its mean prediction (not what the code does)")
    a = p.parse_args()
    global MODEL_NOISE
    MODEL_NOISE = a.model_noise == "sample"

    run = pathlib.Path(a.run_dir)
    args = argparse.Namespace(**json.load(open(run / "args.json")))
    ep = a.episode if a.episode is not None else latest_episode(run / "checkpoints")
    print(f"code: {code_provenance()} | torch {torch.__version__}")
    print(f"run: {run} | checkpoint: episode {ep} | planning_n_step {args.planning_n_step}, gamma {args.gamma}")
    print(f"glucose model in the experiments: {'samples, as the code' if MODEL_NOISE else 'MEAN PREDICTION (counterfactual, not the code)'}")
    policy = ActorCritic(args, True, str(run / "checkpoints" / f"episode_{ep}_Actor.pth"),
                         str(run / "checkpoints" / f"episode_{ep}_Critic.pth"), "cpu")

    logs = load_worker_logs(run / "training" / "data")
    upto = args.n_step * (ep + 1)
    rews = np.concatenate([df["rew"].to_numpy()[df["row"].to_numpy() < upto] for df in logs])
    sigma_r2 = float(rews.var())
    pool = candidate_states(logs, args, args.n_step * max(0, ep + 1 - a.window), upto)
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(len(pool), size=min(a.n_states, len(pool)), replace=False)
    states = [pool[j] for j in pick]
    print(f"sigma_r {math.sqrt(sigma_r2):.4f} | {len(states)} real states from about rollouts {max(0, ep + 1 - a.window)}-{ep} | "
          f"{a.rows} rows per experiment, {a.shared_draws} shared draws per single-source experiment\n")

    with torch.no_grad():
        worst = mirror_check(policy, args, states[:5], sigma_r2, args.n_planning_simulations)
    print(f"[mirror] re-implemented rollout vs the code's expert_search, same random draws, {min(5, len(states))} states: "
          f"max abs difference {worst:.2e} -> {'PASS' if worst < 1e-5 else 'FAIL'}")
    if worst >= 1e-5:
        sys.exit("Mirror check failed: the re-implementation does not match the checked-out code. Stopping.")

    torch.manual_seed(a.seed)
    shared = torch.distributions.Normal(0.0, 1.0)
    N, T = a.rows, args.planning_n_step
    out = {k: [] for k in ["var_all", "first", "later", "model", "rho1", "rho2", "var_G", "var_V", "cov_GV"]}
    t0 = time.time()
    with torch.no_grad():
        for k, st in enumerate(states):
            s = torch.tensor(st).unsqueeze(0).repeat(N, 1, 1)
            feat = torch.zeros(N, 1, args.n_handcrafted_features)
            za, zg = noise("all", T, N, shared)
            R, G, V, _ = planning_return(policy, args, s, feat, za, zg, sigma_r2)
            R, G, V = R.double(), G.double(), V.double()
            var_all = float(R.var())
            out["var_all"].append(var_all)
            out["var_G"].append(float(G.var()))
            out["var_V"].append(float(V.var()))
            out["cov_GV"].append(float(((G - G.mean()) * (V - V.mean())).mean() * N / (N - 1)))
            z0 = za[0].squeeze(1).double()
            if var_all > 0:
                out["rho1"].append(float(np.corrcoef(R.numpy(), z0.numpy())[0, 1]))
                out["rho2"].append(float(np.corrcoef(R.numpy(), (z0 ** 2).numpy())[0, 1]))
            for src in ("first", "later", "model"):
                v = []
                for _ in range(a.shared_draws):
                    za, zg = noise(src, T, N, shared)
                    v.append(float(planning_return(policy, args, s, feat, za, zg, sigma_r2)[0].double().var()))
                out[src].append(float(np.mean(v)) / var_all if var_all > 0 else float("nan"))
            if (k + 1) % 25 == 0:
                print(f"  {k + 1}/{len(states)} states, {time.time() - t0:.0f} s")

    f = {k: np.array(v) for k, v in out.items()}
    null = 1.0 / (N - 1)
    crit = 2.576 / math.sqrt(N - 1)              # |rho| above this: significant at 1% in that state
    print(f"\n[1] Spread of the planning return R across rows, each source alone, as a share of the spread with all "
          f"noise independent (mean over states; median in brackets):")
    for src, name in (("first", "first action (z_a[0])     "), ("later", "later actions (z_a[1..5]) "),
                      ("model", "glucose model (z_g[0..5]) ")):
        x = f[src][np.isfinite(f[src])]
        print(f"    {name} {x.mean():.3f}  ({np.median(x):.3f})")
    print(f"    (shares need not add to 1: sources interact)")
    print(f"    typical sd of R across rows, all noise: {np.sqrt(np.median(f['var_all'])):.3f} (median over states)")

    print(f"\n[2] Dependence of R on the first-step noise z, all noise independent ({len(f['rho1'])} states, {N} rows):")
    for key, name, moves in (("rho1", "corr(R, z)  ", "mu"), ("rho2", "corr(R, z^2)", "sigma")):
        r = f[key]
        print(f"    {name}: mean square {np.mean(r ** 2):.4f} (no dependence: {null:.4f}); mean {np.mean(r):+.4f}; "
              f"significant (1%) in {np.mean(np.abs(r) > crit) * 100:.1f}% of states (no dependence: 1%)  [moves {moves}]")
    excess = max(0.0, float(np.mean(f["rho1"] ** 2) + np.mean(f["rho2"] ** 2) - 2 * null))
    print(f"    share of R's spread explained by the first-step noise (z and z^2, above chance): about {excess:.3f}")

    print(f"\n[3] Which term spreads R (median over states): var(rewards) {np.median(f['var_G']):.4f}, "
          f"var(critic term) {np.median(f['var_V']):.4f}, 2 cov {2 * np.median(f['cov_GV']):+.4f}, var(R) {np.median(f['var_all']):.4f}")


if __name__ == "__main__":
    main()
