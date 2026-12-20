"""D10 test: is the planning noise shared across the 50 simulated rows?

Runs the model code that is checked out (agents/g2p2c/models.py) on the laptop CPU, in seconds.
Model settings are read from a laptop run's args.json (default: results/timing_g2p2c/args.json),
written by the same code. Networks are freshly initialised with fixed seeds: D10 is about how noise
is drawn, not about trained weights. Nothing is written to disk.

Run from the repo root, saying which behaviour you expect:
    .venv\\Scripts\\python.exe tests\\d10_shared_noise.py --expect bug     # code at 37f7b7e (unfixed)
    .venv\\Scripts\\python.exe tests\\d10_shared_noise.py --expect fixed   # after the D10 fix

Each check prints PASS or FAIL against the expectation, and the last line gives the overall result.
Lines marked INFO are reported but do not decide the result.

The test does not depend on D8 or D11: it passes rew_norm_var = 1 and never requires the imagined
returns Gt to differ (under D8 every imagined reward is 10, so Gt is the same in every row).
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.g2p2c.models import ActorCritic  # noqa: E402
from utils import core  # noqa: E402

TOL = 1e-6          # rows count as identical if their spread (max - min) is below this
REPEATS = 20        # planning calls per trial for the argmax-index check
SIGN_RANGE = (13, 37)    # positives among 50 independent N(0, 1) draws: Binomial(50, 0.5), mean 25, sd 3.5


def spread(x):
    x = torch.as_tensor(x, dtype=torch.float64).reshape(x.shape[0], -1)
    return (x.max(dim=0).values - x.min(dim=0).values).max().item()


def sign_balance(out, mean):
    """Positives of sign(out - mean) = sign(z). Exact even for rows clipped at +-1, because mean is in (-1, 1).
    Independent noise gives about half positive; shared noise gives all or none."""
    pos = int(((out - mean) > 0).sum())
    n = out.numel()
    return SIGN_RANGE[0] <= pos <= SIGN_RANGE[1], f"{pos}/{n} rows above their mean (independent: about half)"


class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, passed, detail):
        self.rows.append((name, passed))
        print(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail}")

    @staticmethod
    def info(name, detail):
        print(f"  INFO  {name}: {detail}")


def synthetic_state(args, t):
    """One real state s_t: 12 steps of (CGM, insulin action), scaled to [-1, 1] as the code does."""
    H = args.feature_history
    cgm = core.linear_scaling(x=np.linspace(120 + 20 * t, 180, H), x_min=args.glucose_min, x_max=args.glucose_max)
    ins = np.full(H, -0.5 + 0.2 * t)
    return np.stack([cgm, ins], axis=1).astype(np.float32)          # (H, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--expect", required=True, choices=["bug", "fixed"],
                   help="'bug': D10 present (code at 37f7b7e); 'fixed': per-row noise in both modules")
    p.add_argument("--args-json", default=str(ROOT / "results" / "timing_g2p2c" / "args.json"))
    p.add_argument("--trials", type=int, default=3)
    a = p.parse_args()
    bug = a.expect == "bug"
    args = argparse.Namespace(**json.load(open(a.args_json)))
    N = args.n_planning_simulations
    R = Report()
    print(f"torch {torch.__version__} | numpy {np.__version__} | args from {a.args_json}")
    print(f"expect = {a.expect} | n_planning_simulations = {N}, planning_n_step = {args.planning_n_step}\n")

    z = torch.distributions.Normal(0, 1).sample()
    R.info("[0] Normal(0, 1).sample() with no shape", f"returns shape {tuple(z.shape)}"
           f"{' (one number, broadcast to every row)' if z.dim() == 0 else ''}")

    indices = []
    for t in range(a.trials):
        torch.manual_seed(t)
        np.random.seed(t)
        policy = ActorCritic(args, False, None, None, "cpu")
        actor = policy.Actor
        s_np = synthetic_state(args, t)
        s1 = torch.tensor(s_np).unsqueeze(0)                          # (1, H, 2)
        f1 = torch.zeros(1, 1, args.n_handcrafted_features)           # (1, 1, 1), unused (use_handcraft = 0)
        s, f = s1.repeat(N, 1, 1), f1.repeat(N, 1, 1)                 # as g2p2c.py:220-221
        print(f"===== trial {t} (seed {t}, CGM {120 + 20 * t:.0f} -> 180 mg/dL)")

        with torch.no_grad():
            # [1] Policy head on N identical rows, one call.
            ext, lstm_out = actor.FeatureExtractor.forward(s, f, "batch")
            mu, sigma, act, _ = actor.ActionModule.forward(ext)
            d1 = spread(act)
            inside = (act.abs() < 1).squeeze(1)                       # rows not clipped at +-1
            z_act = ((act - mu) / sigma)[inside]
            if bug:
                R.check("[1] 50 identical rows -> identical actions", d1 < TOL, f"action spread {d1:.3g}")
            else:
                sign_ok, txt = sign_balance(act, mu)
                n_in = int(inside.sum())
                distinct = torch.unique(act[inside]).numel()   # clipped rows can tie at exactly +-1
                R.check("[1] 50 identical rows -> different actions", d1 > TOL and distinct == n_in,
                        f"action spread {d1:.3g}, {distinct} distinct values among {n_in} unclipped rows")
                R.check("[1] noise signs balanced across rows", sign_ok, txt)
                R.info("[1] implied z_i = (a_i - mu) / sigma, unclipped rows",
                       f"mean {z_act.mean().item():+.3f}, sd {z_act.std().item():.3f} (clipping trims the tails)")
            single = torch.stack([actor.ActionModule.forward(ext[i:i + 1])[2] for i in range(N)])
            R.check("[1] control: 50 separate one-row calls -> different actions", spread(single) > TOL,
                    f"spread {spread(single):.3g}")

            # [2] Glucose model on the same state with N DIFFERENT actions.
            acts = torch.linspace(-1, 1, N).unsqueeze(1)
            cgm_mu, cgm_sigma, cgm_s = actor.GlucoseModel.forward(lstm_out, acts, "batch")
            unclamped = (cgm_s.abs() < 1).squeeze(1)
            zp = ((cgm_s - cgm_mu) / cgm_sigma)[unclamped]
            d2 = spread(zp) if zp.numel() > 1 else float("nan")
            R.check("[2] control: glucose means differ across rows (inputs differ)", spread(cgm_mu) > TOL,
                    f"mean spread {spread(cgm_mu):.3g}")
            if bug:
                R.check("[2] glucose noise z' identical across rows", d2 < TOL,
                        f"z' spread {d2:.3g} over {int(unclamped.sum())} unclamped rows")
            else:
                sign_ok, txt = sign_balance(cgm_s, cgm_mu)
                n_in = int(unclamped.sum())
                distinct = torch.unique(zp).numel()
                R.check("[2] glucose noise z'_i differs across rows", d2 > TOL and distinct == n_in,
                        f"z' spread {d2:.3g}, {distinct} distinct values among {n_in} unclamped rows")
                R.check("[2] noise signs balanced across rows", sign_ok, txt)
                R.info("[2] implied z'_i, unclamped rows",
                       f"mean {zp.mean().item():+.3f}, sd {zp.std().item():.3f} (clamping trims the tails)")

            # [3] The full planning call, as in g2p2c.py:222-227, repeated REPEATS times.
            first = None
            for r in range(REPEATS):
                expert_pi, mu_e, sigma_e, term_s, term_f, Gt = actor.expert_search(
                    s, f.clone(), np.array(1.0), mode="batch")
                v_term, _, _ = policy.evaluate_critic(term_s, term_f, action=None, cgm_pred=False)
                returns = Gt + v_term.unsqueeze(1) * (args.gamma ** args.planning_n_step)
                idx = torch.max(returns, 0)[1][0].item()
                indices.append(idx)
                if first is None:
                    first = (spread(expert_pi), spread(term_s), spread(Gt), spread(returns), idx,
                             tuple(expert_pi.shape), tuple(mu_e.shape), tuple(Gt.shape))
            d_a, d_s, d_g, d_r, idx0, shp_pi, shp_mu, shp_g = first
            if bug:
                R.check("[3] planning rollouts identical (first actions, terminal states, Gt + V)",
                        max(d_a, d_s, d_r) < TOL, f"spreads {d_a:.3g}, {d_s:.3g}, {d_r:.3g}")
            else:
                R.check("[3] planning rollouts differ (first actions, terminal states, Gt + V)",
                        min(d_a, d_s, d_r) > TOL, f"spreads {d_a:.3g}, {d_s:.3g}, {d_r:.3g}")
            R.info("[3] imagined returns Gt", f"spread {d_g:.3g}, row 0 = {Gt[0].item():.4g} "
                   "(Gt = 60 in every row means every imagined reward is 10, i.e. D8; not part of this test)")
            R.check("[4] planning output shapes", shp_pi == (N, 1) and shp_mu == (N, 1) and shp_g == (N, 1),
                    f"expert_pi {shp_pi}, mu {shp_mu}, Gt {shp_g}")

        # [4] Shapes in batch mode, and the single-state (worker) path.
        with torch.no_grad():
            R.check("[4] batch shapes: mu, sigma, action, cgm",
                    all(tuple(x.shape) == (N, 1) for x in (mu, sigma, act, cgm_s)),
                    f"{tuple(mu.shape)}, {tuple(sigma.shape)}, {tuple(act.shape)}, {tuple(cgm_s.shape)}")
            try:
                step = policy.get_action(s_np, np.zeros(args.n_handcrafted_features, dtype=np.float32))
                ok = step["action"].shape == (1,) and step["a_cgm"].shape == (1,)
                R.check("[4] single-state path (worker get_action) runs", ok,
                        f"action {step['action'].shape}, a_cgm {step['a_cgm'].shape}")
            except Exception as e:  # noqa: BLE001
                R.check("[4] single-state path (worker get_action) runs", False, f"{type(e).__name__}: {e}")

            # [5] INFO: does a single-state call still use the same random number as the original code?
            ext1, lstm1 = actor.FeatureExtractor.forward(torch.tensor(s_np), None, "forward")
            torch.manual_seed(100 + t)
            z_ref = torch.distributions.Normal(0, 1).sample()             # what the original code draws
            mu1, sg1, _, _ = actor.ActionModule.forward(ext1)
            expected = torch.clamp(mu1 + sg1 * z_ref, -1, 1)
            torch.manual_seed(100 + t)
            _, _, a1, _ = actor.ActionModule.forward(ext1)
            same = torch.equal(a1, expected)
            R.info("[5] single-state action equals the original code's draw with the same seed",
                   f"{'yes' if same else 'no'} (if yes, a fixed run follows the baseline exactly until the "
                   "first batched call; if no, it diverges from the first action)")
        print()

    n0 = sum(i == 0 for i in indices)
    print("===== across trials")
    if bug:
        R.check("[3] argmax always returns row 0", n0 == len(indices), f"row 0 in {n0}/{len(indices)} planning calls")
    else:
        R.check("[3] argmax not always row 0", n0 < len(indices),
                f"row 0 in {n0}/{len(indices)} planning calls; {len(set(indices))} different rows chosen")

    failed = [n for n, ok in R.rows if not ok]
    print(f"\nRESULT (expect = {a.expect}): {'PASS' if not failed else 'FAIL'} "
          f"({len(R.rows) - len(failed)}/{len(R.rows)} checks passed)")
    if failed:
        print("Failed checks:\n  " + "\n  ".join(sorted(set(failed))))
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
