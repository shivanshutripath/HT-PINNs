"""pin_fourier.py - the single network of pin_onenet.py with Fourier features (revision, review check).

The plain tanh network of t/T in pin_onenet.py is spectrally biased: it cannot form the 17-ms
slips of a 1.48-s window within the training schedule of the HT-PINN. A standard remedy is a
Fourier-feature input: u = t/T is mapped to (sin 2 pi B u, cos 2 pi B u) with 16 fixed random
frequencies B ~ sigma N(0, 1), sigma = 10 cycles per window, followed by the tanh MLP. Width 86
gives 10,494 weights (plain network 10,502; HT-PINN at J = 8: 10,674). Everything else is the
baseline of pin_onenet.py (OneNet.piece, loss, 64 collocation points per piece unless stated,
dp.train schedule, Algorithm 1's seeds, jump-time initialization and jitter).

Tasks (noise seed 0, 3 starts each):
  true      the true sequence (J = 8), jump times trained from the segmentation (as in Algorithm 1)
  J0        the J = 0 candidate (mode S only), 64 collocation points: is it rejected (loss >= 10)?
  J0_256    the J = 0 candidate with 256 collocation points
Usage (inside pin_extraction): python3 pin_fourier.py --workers 4 [--only true J0 J0_256]
Writes results/onenet/fourier_<task>.json
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import dapinn as dp  # noqa: E402
import dapinn_pin as pin  # noqa: E402
import pin_variants as pv  # noqa: E402
import pin_onenet as on  # noqa: E402

SIGMA, N_FREQ, WIDTH = 10.0, 16, 86


class FourierNet(torch.nn.Module):
    def __init__(self, n_out, scale, n_freq=N_FREQ, sigma=SIGMA, width=WIDTH, depth=2):
        super().__init__()
        self.register_buffer("B", sigma * torch.randn(1, n_freq))          # fixed, not trained
        layers, n_in = [], 2 * n_freq
        for _ in range(depth):
            layers.append(torch.nn.Linear(n_in, width))
            n_in = width
        self.hidden = torch.nn.ModuleList(layers)
        self.out = torch.nn.Linear(n_in, n_out)
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float64))
        for layer in list(self.hidden) + [self.out]:
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, u):                     # u = t / T, shape (N, 1)
        z = 2.0 * math.pi * u @ self.B
        x = torch.cat([torch.sin(z), torch.cos(z)], 1)
        for layer in self.hidden:
            x = torch.tanh(layer(x))
        return self.out(x) * self.scale


class OneNetFourier(on.OneNet):
    def __init__(self, family, sigma0, guard_seq, t_data, y_data, y_scale, n_colloc=64, weights=(1.0, 1.0, 1.0),
                 seed=0):
        super().__init__(family, sigma0, guard_seq, t_data, y_data, y_scale, n_colloc=n_colloc, weights=weights,
                         seed=seed)
        torch.manual_seed(seed)
        self.net = FourierNet(family.n_state, family.state_scale)


def task(spec):
    name, r = spec
    cfg = on.config(0)
    if name == "J0_256":
        cfg["n_colloc"] = 256
    fam, (t, U, Ud, truth, c, ref) = pv.family()
    tk, yk = pv.data(cfg)
    J = 8 if name == "true" else 0
    cand = fam.candidates(J)
    ci = next(k for k, (s0, g) in enumerate(cand) if tuple(g) == (pv.TRUE_GUARDS if J == 8 else ()))
    tau_init = pv.init_times(cfg, tk, yk, J).tolist()
    seed = cfg["seed"] + 1000 * J + 100 * ci + r
    model = OneNetFourier(fam, "S", cand[ci][1], tk, yk, cfg["y_scale"], n_colloc=cfg["n_colloc"], seed=seed,
                          weights=tuple(cfg["weights"]))
    rng = np.random.default_rng(seed)
    dp.set_jump_times(model, np.asarray(tau_init) + (pin.CFG["jitter"] * fam.T * rng.standard_normal(J) if r else 0.0))
    t0 = time.perf_counter()
    loss, terms = dp.train(model, **pin.TRAIN)
    e = dict(variant=f"fourier_{name}", noise_seed=0, J=J, c=ci, sigma0="S", guards=list(cand[ci][1]), restart=r,
             loss=loss, terms=terms, theta=model.theta_values(),
             jump_times=model.jump_times().detach().numpy()[1:J + 1].tolist(), tau_init=tau_init,
             seconds=time.perf_counter() - t0, n_weights=on.n_weights(model), quick=False)
    out = on.describe_model(model, e)
    # aliasing check: the flow term on 2960 collocation points per piece
    import copy
    mm = copy.deepcopy(model)
    mm.s_colloc = ((torch.arange(2960) + 0.5) / 2960).reshape(-1, 1).to(torch.float64)
    total_f, terms_f = mm.loss()
    out.update(variant=name, n_colloc=cfg["n_colloc"], sigma=SIGMA, n_freq=N_FREQ, width=WIDTH,
               flow_on_2960_per_piece=float(terms_f["flow"].detach()), loss_on_2960_per_piece=float(total_f.detach()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    names = args.only or ["true", "J0", "J0_256"]
    specs = [(n, r) for n in names for r in range(3)]
    specs.sort(key=lambda s: 0 if s[0] == "true" else 1)
    res = {n: [] for n in names}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task, s) for s in specs]
        for fut in as_completed(futs):
            o = fut.result()
            res[o["variant"]].append(o)
            errs = o["jump_time_err_ms"]
            print(f"[fourier {o['variant']}] r={o['restart']}: loss {o['loss']:.4g} "
                  f"{ {k: round(v, 3) for k, v in o['terms'].items()} } theta err % "
                  f"{ {k: round(v, 2) for k, v in o['theta_rel_err_pct'].items()} } "
                  f"max event err {max(errs):.1f} ms " if errs else "", f"v err {100 * o['rel_l2_v']:.1f} %, "
                  f"flow on 2960/piece {o['flow_on_2960_per_piece']:.4g} ({o['seconds']:.0f} s; "
                  f"{time.perf_counter() - t0:.0f} s elapsed)", flush=True)
    for n in names:
        rows = sorted(res[n], key=lambda o: o["restart"])
        best = min(rows, key=lambda o: o["loss"])
        with open(on.OUT / f"fourier_{n}.json", "w") as f:
            json.dump(dict(variant=n, sigma=SIGMA, n_freq=N_FREQ, width=WIDTH, n_weights=best["n_weights"],
                           best_restart=best["restart"], best=best, losses=[o["loss"] for o in rows],
                           environment=dp.environment(), runs=rows), f, indent=1, default=float)
        print(f"[fourier {n}] best of 3: loss {best['loss']:.4g}, theta err % "
              f"{ {k: round(v, 2) for k, v in best['theta_rel_err_pct'].items()} }, weights {best['n_weights']}",
              flush=True)


if __name__ == "__main__":
    main()
