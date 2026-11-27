"""Test of the known time component of hpinn.HybridPINN (HybridFamily.time_index).

A ball bounces on a floor that oscillates as q_f(t) = A sin(2 pi t / P) and is pushed by a
periodic force, so that both the vector field and the guard depend on the time:

    xi = (q, v, t),   q' = v,   v' = -g + B cos(2 pi t / P_B),   t' = 1,
    guard   gamma = q - q_f(t)                    (the ball reaches the floor),
    reset   v+ = q_f'(t) - mu (v - q_f'(t))       (restitution of the relative velocity),
            q and t unchanged.

The exact solution is computed by event detection: closed-form flights, and the impact
times as the roots of the guard along the flight (scipy.optimize.brentq), cross-checked
with scipy.integrate.solve_ivp and its event location.  The forward problem (mu fixed, no
data) is trained for the true jump structure with the settings of config.py (networks,
weights, Adam + L-BFGS + L-BFGS with tau fixed), from jump times equally spaced in (0, T)
as in exp_forward.py.  Checked:

  * the networks have n_state - 1 outputs (state_scale without the time entry);
  * the time component of the PINN is exactly the time: tau_j + s (tau_{j+1} - tau_j) at
    the collocation points and on the defect grid, tau_j and tau_{j+1} at the endpoints,
    t itself in predict and arc; its flow, init and jump residuals are exactly zero;
  * the guard value just before a jump is differentiable in the jump times: autograd
    d gamma / d alpha equals the analytic -q_f'(tau_j) d tau_j / d alpha;
  * the autograd rate HybridFamily.gamma_dot equals the analytic rate v - q_f'(t);
  * the defect (17) is below DELTA_TOL, and the PINN is close to the exact solution;
  * ParametricHybridPINN and invalid settings of time_index raise errors.

Run (from the code directory), about 15 s:
    KMP_DUPLICATE_LIB_OK=TRUE python3 tests/test_time_component.py
    KMP_DUPLICATE_LIB_OK=TRUE python3 -m pytest tests/test_time_component.py -q -s
"""
import functools
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import config as cf  # noqa: E402  (one torch thread, float64)
import hpinn as hp  # noqa: E402

MU = 0.8                 # restitution coefficient (fixed: forward problem)
SEED = 0                 # network seed


# =============================================================================
# The test system
# =============================================================================
class MovingFloorBall(hp.HybridFamily):
    """Ball on a floor moving as q_f(t) = A sin(w t), with the force m B cos(w_B t):
    xi = (q, v, t), time_index = 2, one mode, one guard q - q_f(t).  gamma_dot is NOT
    overridden: the default (autograd) of HybridFamily is under test."""

    modes = (0,)
    guards = {0: (0,)}
    nu = {(0, 0): 0}
    n_state = 3
    mu_names = ("mu",)
    time_index = 2

    def __init__(self, q0=0.6, v0=0.0, T=1.6, g=9.81, A=0.05, P=0.4, B=3.0, PB=0.8, mu_box=((0.3, 1.0),)):
        self.g, self.A, self.w, self.B, self.wB = float(g), float(A), 2 * math.pi / P, float(B), 2 * math.pi / PB
        self.xi0 = np.array([q0, v0, 0.0])
        self.sigma0 = 0
        self.T = float(T)
        self.mu_box = tuple(mu_box)
        vmax = math.sqrt(v0 ** 2 + 2 * self.g * max(q0, 0.0))
        self.state_scale = np.array([max(q0, 0.1), max(vmax, 0.1), 1.0])    # the time entry is not used

    def floor(self, t):
        return self.A * torch.sin(self.w * t)

    def floor_rate(self, t):
        return self.A * self.w * torch.cos(self.w * t)

    def f(self, mode, xi, mu):
        v, t = xi[..., 1], xi[..., 2]
        return torch.stack([v, -self.g + self.B * torch.cos(self.wB * t), torch.ones_like(t)], -1)

    def gamma(self, mode, i, xi, mu):
        return xi[..., 0] - self.floor(xi[..., 2])

    def reset(self, mode, i, xi, mu):
        vf = self.floor_rate(xi[..., 2])
        return torch.stack([xi[..., 0], vf - mu[..., 0] * (xi[..., 1] - vf), xi[..., 2]], -1)

    def h(self, xi):
        return xi[..., :1]

    def gamma_dot_exact(self, xi):
        """The analytic rate of the guard along the flow: v - q_f'(t)."""
        return xi[..., 1] - self.floor_rate(xi[..., 2])


class MovingFloorGap(MovingFloorBall):
    """The same system observed through the gap y = q - q_f(t), an output that depends on t."""

    def h(self, xi):
        return (xi[..., 0] - self.floor(xi[..., 2])).unsqueeze(-1)


class MovingFloorReference:
    """Exact solution: closed-form flights; impact = first root of the guard along the
    flight where it decreases (grid scan, then brentq to machine precision)."""

    def __init__(self, fam: MovingFloorBall, mu, scan_step=1e-4):
        self.fam, self.mu = fam, float(mu)
        self.taus, self.post = [], [(0.0, float(fam.xi0[0]), float(fam.xi0[1]))]
        t, q, v = self.post[0]
        for _ in range(100):
            s = np.arange(t + scan_step, fam.T + scan_step, scan_step)
            gam = self.flight(t, q, v, s)[0] - fam.A * np.sin(fam.w * s)
            neg = np.nonzero(gam < 0)[0]
            if len(neg) == 0 or s[neg[0]] > fam.T:
                break
            k = neg[0]
            lo = s[k - 1] if k > 0 else t + 1e-12
            tau = brentq(lambda x: self.flight(t, q, v, x)[0] - fam.A * np.sin(fam.w * x), lo, s[k],
                         xtol=1e-15, rtol=1e-15)
            qm, vm = self.flight(t, q, v, tau)
            vf = fam.A * fam.w * math.cos(fam.w * tau)
            t, q, v = tau, qm, vf - self.mu * (vm - vf)
            self.taus.append(tau)
            self.post.append((t, q, v))

    @property
    def J(self):
        return len(self.taus)

    def flight(self, t0, q, v, s):
        """(q, v) at time(s) s of the flight that starts at (t0, q, v)."""
        f = self.fam
        d = np.asarray(s, dtype=float) - t0
        qs = q + v * d - 0.5 * f.g * d ** 2 + (f.B / f.wB) * ((math.cos(f.wB * t0) - np.cos(f.wB * (t0 + d))) / f.wB
                                                            - math.sin(f.wB * t0) * d)
        vs = v - f.g * d + (f.B / f.wB) * (np.sin(f.wB * (t0 + d)) - math.sin(f.wB * t0))
        return qs, vs

    def arc(self, j, t):
        """Arc j (flight after jump j) at times t, as (q, v) columns."""
        t0, q, v = self.post[j]
        return np.stack(self.flight(t0, q, v, t), -1)

    def solve_ivp_impacts(self, rtol=1e-12, atol=1e-12):
        """The impact times from scipy.integrate.solve_ivp with event location (check)."""
        f = self.fam

        def rhs(t, x):
            return [x[1], -f.g + f.B * math.cos(f.wB * t)]

        def hit(t, x):
            return x[0] - f.A * math.sin(f.w * t)
        hit.terminal, hit.direction = True, -1
        t0, x, out = 0.0, [float(f.xi0[0]), float(f.xi0[1])], []
        while t0 < f.T and len(out) < 100:
            sol = solve_ivp(rhs, (t0, f.T), x, events=hit, rtol=rtol, atol=atol, first_step=1e-6)
            if not sol.t_events[0].size:
                break
            te, (qe, ve) = sol.t_events[0][0], sol.y_events[0][0]
            vf = f.A * f.w * math.cos(f.w * te)
            out.append(te)
            t0, x = te, [qe, vf - self.mu * (ve - vf)]
            # step off the floor so that the event at t0 is not found again
            sol = solve_ivp(rhs, (t0, t0 + 1e-6), x, rtol=rtol, atol=atol)
            t0, x = sol.t[-1], list(sol.y[:, -1])
        return np.array(out)


# =============================================================================
# The trained forward problem (shared by the tests)
# =============================================================================
@functools.lru_cache(maxsize=None)
def trained():
    torch.set_num_threads(1)
    fam = MovingFloorBall()
    ref = MovingFloorReference(fam, MU)
    model = hp.HybridPINN(fam, (0,) * ref.J, None, None, width=cf.WIDTH, depth=cf.DEPTH, act=cf.ACT,
                          n_colloc=cf.N_COLLOC, weights=cf.weights(data=False), mu_fixed=MU, seed=SEED)
    model.set_jump_times(np.linspace(0.0, fam.T, ref.J + 2)[1:-1])
    t0 = time.perf_counter()
    hist = hp.train(model, **cf.TRAIN)
    seconds = time.perf_counter() - t0
    return fam, ref, model, hist, model.defect(), seconds


def errors(model, ref):
    """Jump-time error and max |xi_hat - xi*| (q, v) on the common part of each interval."""
    th = model.taus().detach().numpy()
    ts = np.array([0.0] + list(ref.taus) + [ref.fam.T])
    out = dict(tau_err=float(np.max(np.abs(th[1:-1] - ts[1:-1]))) if ref.J else 0.0, q_err=0.0, v_err=0.0)
    for j in range(ref.J + 1):
        a, b = max(th[j], ts[j]), min(th[j + 1], ts[j + 1])
        tt = np.linspace(a, b, 2001)
        xa, _ = model.arc(j, tt)
        e = np.abs(xa[:, :2] - ref.arc(j, tt))
        out["q_err"], out["v_err"] = max(out["q_err"], float(e[:, 0].max())), max(out["v_err"], float(e[:, 1].max()))
    return out


# =============================================================================
# Tests
# =============================================================================
def test_reference_event_detection():
    """brentq impacts on the closed-form flights agree with solve_ivp's event location."""
    fam = MovingFloorBall()
    ref = MovingFloorReference(fam, MU)
    ivp = ref.solve_ivp_impacts()
    assert ref.J == 2 and len(ivp) == ref.J, (ref.taus, ivp)
    assert np.max(np.abs(ivp - np.array(ref.taus))) < 1e-8
    for j in range(1, ref.J + 1):            # the guard decreases at each impact, increases after the reset
        t, q, v = ref.post[j]
        qm, vm = ref.flight(*ref.post[j - 1], t)
        vf = fam.A * fam.w * math.cos(fam.w * t)
        assert vm - vf < -1.0 and v - vf > 0.5 and abs(qm - fam.A * math.sin(fam.w * t)) < 1e-12


def test_network_has_one_output_less():
    fam = MovingFloorBall()
    model = hp.HybridPINN(fam, (0, 0), mu_fixed=MU)
    assert model.time_index == 2 and model.net.n_out == fam.n_state - 1
    assert torch.equal(model.net.out_scale, torch.as_tensor(fam.state_scale[:2]))


def test_time_component_is_exact():
    fam, ref, model, hist, d, _ = trained()
    mu, P, k = model.mu(), model.J + 1, fam.time_index
    with torch.no_grad():
        taus, deltas = model.taus(), model.deltas()
        for S in (model.s_colloc.expand(P, -1), torch.linspace(0.0, 1.0, 4001).expand(P, -1)):
            xi, xidot = model.intervals(S)
            assert torch.equal(xi[..., k], taus[:-1].view(-1, 1) + S * deltas.view(-1, 1))
            assert torch.equal(xidot[..., k], torch.ones_like(S))
            assert torch.equal((xidot - model._flow_field(xi, mu))[..., k], torch.zeros_like(S))   # flow residual
            assert float(xi[..., k].min()) >= 0.0 and float(xi[..., k].max()) <= fam.T * (1 + 1e-14)
        x0, x1 = model.endpoints()
        assert torch.equal(x0[:, k], taus[:-1]) and torch.equal(x1[:, k], taus[1:]) and float(x0[0, k]) == 0.0
        assert float((x0[0] - model.xi0)[k]) == 0.0                                            # init residual
        for j in range(1, model.J + 1):                                                      # jump residuals
            assert float((x0[j] - fam.reset(0, 0, x1[j - 1], mu))[k]) == 0.0
    tg = np.linspace(0.0, fam.T, 3001)
    xi, _ = model.predict(tg)
    assert np.array_equal(xi[:, k], tg)
    th = model.taus().detach().numpy()
    for j in range(model.J + 1):
        tt = np.linspace(th[j], th[j + 1], 501)
        xa, xd = model.arc(j, tt)
        assert np.array_equal(xa[:, k], tt) and np.array_equal(xd[:, k], np.ones_like(tt))


def test_data_term_uses_the_sample_times():
    """With an output h that depends on t, L_data must use the sample times t_k: it equals the
    misfit of h(predict(t_k)), whose time column is t_k itself."""
    fam = MovingFloorGap()
    ref = MovingFloorReference(fam, MU)
    rng = np.random.default_rng(0)
    tk = np.sort(rng.uniform(0.0, fam.T, 60))
    jk = np.searchsorted(ref.taus, tk, side="right")
    qk = np.array([ref.arc(j, np.array([t]))[0, 0] for j, t in zip(jk, tk)])
    yk = (qk - fam.A * np.sin(fam.w * tk) + 1e-3 * rng.standard_normal(len(tk))).reshape(-1, 1)
    model = hp.HybridPINN(fam, (0,) * ref.J, tk, yk, mu_init=0.6, seed=1)
    model.set_jump_times(np.linspace(0.0, fam.T, ref.J + 2)[1:-1])
    data = float(model.loss_terms()["data"].detach())
    xi, _ = model.predict(tk)
    assert np.array_equal(xi[:, fam.time_index], tk)
    expected = float(np.mean((xi[:, 0] - fam.A * np.sin(fam.w * tk) - yk[:, 0]) ** 2))
    assert abs(data - expected) <= 1e-12 * expected, (data, expected)


def test_guard_is_differentiable_in_jump_times():
    """d gamma(x_hat(tau_j^-)) / d alpha = (d gamma / dt) d tau_j / d alpha: the network value
    at s = 1 does not depend on alpha, the time component tau_j does."""
    fam, ref, model, hist, d, _ = trained()
    mu = model.mu()
    p = torch.softmax(model.alpha, 0).detach().numpy()
    ddelta_dalpha = fam.T * (np.diag(p) - np.outer(p, p))          # [i, k] = d delta_i / d alpha_k
    for j in range(1, model.J + 1):
        _, x1 = model.endpoints()
        g = fam.gamma(0, 0, x1[j - 1], mu)
        (grad,) = torch.autograd.grad(g, model.alpha)
        tau_j = float(model.taus()[j].detach())                    # tau_j = delta_0 + ... + delta_{j-1}
        expected = -fam.A * fam.w * math.cos(fam.w * tau_j) * ddelta_dalpha[:j].sum(0)
        assert np.abs(expected).max() > 1e-3
        assert np.allclose(grad.numpy(), expected, rtol=1e-12, atol=1e-14), (grad, expected)


def test_gamma_dot_autograd_equals_analytic():
    fam, ref, model, hist, d, _ = trained()
    assert type(fam).gamma_dot is hp.HybridFamily.gamma_dot          # the default (autograd) is tested
    mu = model.mu()
    with torch.no_grad():
        xi, _ = model.intervals(torch.linspace(0.0, 1.0, 4001).expand(model.J + 1, -1))
        x0, x1 = model.endpoints()
    rng = np.random.default_rng(0)
    xr = torch.as_tensor(np.column_stack([rng.uniform(-0.1, 1.0, 1000), rng.uniform(-5, 5, 1000),
                                          rng.uniform(0, fam.T, 1000)]))
    for x in (xi, x1, xr):
        gd = fam.gamma_dot(0, 0, x, mu).detach()
        assert gd.shape == x.shape[:-1]
        assert float((gd - fam.gamma_dot_exact(x)).abs().max()) < 1e-12


def test_defect_and_errors():
    fam, ref, model, hist, d, seconds = trained()
    e = errors(model, ref)
    print(f"\n  moving-floor ball, J = {ref.J}, exact tau = {np.round(ref.taus, 6).tolist()}, "
          f"PINN tau = {np.round(model.tau_value(), 6).tolist()}, training {seconds:.1f} s ({hist['n_evals']} evaluations)")
    print("  defect: " + ", ".join(f"{a} {b:.2e}" for a, b in d.items() if a != "rms"))
    print(f"  errors: tau {e['tau_err']:.2e}, q {e['q_err']:.2e} m, v {e['v_err']:.2e} m/s")
    assert d["delta"] <= cf.DELTA_TOL
    assert e["tau_err"] < 1e-3 and e["q_err"] < 5e-3 and e["v_err"] < 1e-2


def test_invalid_settings_raise():
    try:
        hp.ParametricHybridPINN(MovingFloorBall(), (0, 0), (0.7, 0.9))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("ParametricHybridPINN accepted a family with time_index")
    bad_start = MovingFloorBall()
    bad_start.xi0 = np.array([0.6, 0.0, 0.1])
    bad_index = MovingFloorBall()
    bad_index.time_index = 3
    bad_rate = MovingFloorBall()                       # f does not return t' = 1
    bad_rate.f = lambda mode, xi, mu: torch.stack([xi[..., 1], -9.81 + 0 * xi[..., 1], 0 * xi[..., 1]], -1)
    bad_reset = MovingFloorBall()                      # the reset changes the time
    bad_reset.reset = lambda mode, i, xi, mu: torch.stack([xi[..., 0], -xi[..., 1], 0 * xi[..., 2]], -1)
    for fm in (bad_start, bad_index, bad_rate, bad_reset):
        try:
            hp.HybridPINN(fm, (0,), mu_fixed=MU)
        except ValueError:
            pass
        else:
            raise AssertionError("HybridPINN accepted an invalid time component")


if __name__ == "__main__":
    t_start = time.perf_counter()
    failed = 0
    for name, fn in [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]:
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except Exception as err:             # report every failing test, then exit with an error
            failed += 1
            print(f"FAIL {name}: {type(err).__name__}: {err}", flush=True)
    print(f"{'all tests passed' if not failed else f'{failed} test(s) failed'} ({time.perf_counter() - t_start:.0f} s)")
    sys.exit(1 if failed else 0)
