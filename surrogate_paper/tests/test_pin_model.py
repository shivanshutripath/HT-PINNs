"""Tests of pin_model.py: the pin family of the robotic-disassembly example, its measured
input, the reference solution, and the model against the MuJoCo pull.

  * the data: 1481 samples at 1 kHz on [0, 1.48] s, noise from numpy.random.default_rng(seed);
  * the spline of the hook height: interpolation, C^2 continuity, numpy = torch, autograd
    derivatives = the stored ones, and the recorded hook speed (U_n = U_{n-1} + dt Ud_n, so
    Ud_n is matched at t_n - dt/2, and at t_n up to the half-step offset |U''| dt/2);
  * the family: candidates (J = 0..9: 1, 1, 2, 1, 2, 1, 2, 1, 2, 1), mode sequences, string
    labels in HybridPINN, the known time component, scaled f and guards = the SI model;
  * (a) the analytic gamma_dot = the autograd default of HybridFamily, for every mode and
    guard, with the default and with other scales;
  * (b) the guards along the noise-free MuJoCo trajectory: those of the current MuJoCo mode
    stay >= 0 up to small violations, and at each MuJoCo event the triggering guard is about
    0 and decreases (the rates are the transversality margins);
  * the reference solution: structure S K S K S K S K R, guard conditions at its events,
    the analytic sensitivity of the first breakaway, tolerance check, phase restarts;
  * (c) the defect floor for MuJoCo data: a HybridPINN of the true structure fitted to the
    dense (4 kHz) noise-free MuJoCo deflection with the physics terms, with mu and the jump
    times fixed at (0.45, 0.30) and the MuJoCo events, and with both trained (two fits of a
    few minutes, run in two processes; set PIN_SKIP_FLOOR=1 to skip them).

Run (from the code directory), about 6 minutes with the defect floor:
    KMP_DUPLICATE_LIB_OK=TRUE python3 tests/test_pin_model.py
    KMP_DUPLICATE_LIB_OK=TRUE python3 -m pytest tests/test_pin_model.py -q -s
"""
import functools
import os
import sys
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cf  # noqa: E402  (one torch thread, float64)
import hpinn as hp  # noqa: E402
import pin_model as pm  # noqa: E402

OTHER_SCALES = dict(ell=0.005, v_ref=0.5, F_ref=4.0, t_unit=0.1)     # a second set of units


@functools.lru_cache(maxsize=None)
def family(**kw):
    return pm.PinExtraction(**kw)


@functools.lru_cache(maxsize=None)
def meas():
    return pm.measurements(seed=0)


def random_states(fam, n=2000, seed=0):
    """Scaled states over the range of the pull (and beyond): delta in [-1, 12] mm, v in
    [-0.5, 1.5] m/s, t in [0, T]."""
    rng = np.random.default_rng(seed)
    return torch.as_tensor(fam.scaled_state(rng.uniform(-1e-3, 1.2e-2, n), rng.uniform(-0.5, 1.5, n),
                                            rng.uniform(0.0, fam.T_si, n)))


# =============================================================================
# Data and measured input
# =============================================================================
def test_data():
    m = meas()
    K = len(m["t"])
    assert K == 1481 and m["y"].shape == (K, 1)
    assert np.max(np.abs(m["t"] - np.arange(K) * 1e-3)) < 1e-11
    tr = m["truth"]
    assert len(tr["t"]) == 5921 and np.array_equal(m["t"], tr["t"][::4])
    zeta = m["y"][:, 0] - tr["delta"][::4]
    expected = np.random.default_rng(0).normal(0.0, pm.NOISE, K)
    assert np.array_equal(zeta, (tr["delta"][::4] + expected) - tr["delta"][::4])
    assert abs(zeta.std() - pm.NOISE) < 0.1 * pm.NOISE
    assert not np.array_equal(pm.measurements(seed=1)["y"], m["y"])
    assert [e[1] for e in m["events"]] == list(pm.TRUE_GUARDS)
    assert [e[0] for e in m["events"]] == [0.5975, 0.6145, 0.884, 0.901, 1.1705, 1.1875, 1.457, 1.464]
    print(f"\n  data: K = {K}, noise std of this draw {zeta.std():.4e} m (nominal {pm.NOISE})")


def test_hook_spline():
    fam = family()
    e = pm.hook_spline_errors(fam)
    print(f"\n  spline ({e['bc']}, {e['knots']} knots): interpolation error {e['max_abs_interp_error']:.1e} m; "
          f"max |U'(t_n) - Ud_n| {e['max_abs_dU_minus_Ud_at_samples']:.4e} m/s (half step |U''|max dt/2 = "
          f"{e['half_step_bound']:.4e}); max |U'(t_n - dt/2) - Ud_n| {e['max_abs_dU_minus_Ud_at_midpoints']:.3e} m/s "
          f"(rms {e['rms_dU_minus_Ud_at_midpoints']:.2e}); jumps at knots d0 {e['max_jump_d0']:.1e} "
          f"d1 {e['max_jump_d1']:.1e} d2 {e['max_jump_d2']:.1e}")
    assert e["max_abs_interp_error"] < 1e-15
    assert e["max_jump_d0"] < 1e-15 and e["max_jump_d1"] < 1e-12 and e["max_jump_d2"] < 1e-9
    assert e["torch_vs_numpy"] == 0.0
    assert e["max_abs_dU_minus_Ud_at_midpoints"] < 1e-5
    assert e["max_abs_dU_minus_Ud_at_samples"] <= 1.01 * e["half_step_bound"]
    # autograd derivatives of the torch evaluation = the stored derivatives (also at the knots)
    hk = fam.hook
    tt = torch.cat([torch.linspace(0.0, fam.T_si, 20001), hk.knots_t[::7]]).requires_grad_(True)
    for nu in (0, 1):
        (d,) = torch.autograd.grad(hk.torch(tt, nu).sum(), tt)
        assert float((d - hk.torch(tt.detach(), nu + 1)).abs().max()) < 1e-12
    # clamped to the window: outside [0, T] the end pieces are continued
    x = torch.tensor([-1e-4, fam.T_si + 1e-4])
    assert torch.isfinite(hk.torch(x, 2)).all()


# =============================================================================
# The family
# =============================================================================
def test_candidates_and_modes():
    fam = family()
    counts = {J: len(fam.candidates(J)) for J in range(10)}
    assert counts == {0: 1, 1: 1, 2: 2, 3: 1, 4: 2, 5: 1, 6: 2, 7: 1, 8: 2, 9: 1}, counts
    assert fam.candidates(2) == [("breakaway", "arrest"), ("breakaway", "exit")]
    assert pm.TRUE_GUARDS in fam.candidates(8)
    assert "".join(fam.mode_sequence(pm.TRUE_GUARDS)) == "SKSKSKSKR"
    for J in range(10):                     # every candidate is admissible and visits R at most at the end
        for seq in fam.candidates(J):
            ms = fam.mode_sequence(seq)
            assert "R" not in ms[:-1] and all(i in fam.guards[m] for m, i in zip(ms[:-1], seq))
    print(f"\n  candidates per J: {counts}")


def test_hybrid_pinn_with_string_labels():
    """HybridPINN with the mode labels 'S', 'K', 'R' and the guard labels: the networks have
    n_state - 1 = 2 outputs, the time is inserted exactly, loss / backward / defect work for
    every candidate up to J = 4, and infer_structure's records are JSON-serializable."""
    fam = family()
    t_s, y_s, noise_s = fam.scaled_data(meas())
    for J in range(5):
        for seq in fam.candidates(J):
            model = hp.HybridPINN(fam, seq, t_s, y_s, **pm.model_kwargs(fam, seed=J))
            model.set_jump_times(np.linspace(0.0, fam.T, J + 2)[1:-1])
            assert model.net.n_out == 2 and model.time_index == 2
            total, terms = model.loss()
            total.backward()
            assert torch.isfinite(total) and all(torch.isfinite(p.grad).all() for p in model.parameters()
                                                 if p.grad is not None)
            d = model.defect()
            assert all(np.isfinite(v) for v in d.values())
            with torch.no_grad():
                xi, xd = model.intervals(model.s_colloc.expand(J + 1, -1))
                taus, deltas = model.taus(), model.deltas()
                assert torch.equal(xi[..., 2], taus[:-1].view(-1, 1) + model.s_colloc * deltas.view(-1, 1))
                assert torch.equal((xd - model._flow_field(xi, model.mu()))[..., 2], torch.zeros_like(xi[..., 2]))
    assert model.weights["data"] == 1.0 / (pm.NOISE / fam.ell) ** 2 and noise_s == pm.NOISE / fam.ell
    import json
    json.dumps(dict(guards=list(pm.TRUE_GUARDS), modes=fam.mode_sequence(pm.TRUE_GUARDS)))


def test_scaled_family_equals_si_model():
    """f and the guards of the scaled family = the SI model (field_si, guard_si) of the
    reference solution, after conversion, for two sets of units."""
    mu = np.array([0.45, 0.30])
    for kw in ({}, OTHER_SCALES):
        fam = family(**kw)
        x = random_states(fam)
        d_s, v_s, t_s = (x[:, q].numpy() for q in range(3))
        delta, v, t = fam.si_state(x.numpy())
        mu_t = torch.as_tensor(mu)
        for mode in fam.modes:
            f = fam.f(mode, x, mu_t).numpy()
            dd, vd = fam.field_si(mode, t, delta, v, mu)
            assert np.allclose(f[:, 0] * fam.ell / fam.t_unit, dd, rtol=1e-13, atol=1e-15)
            assert np.allclose(f[:, 1] * fam.v_ref / fam.t_unit, vd, rtol=1e-13, atol=1e-12)
            assert np.array_equal(f[:, 2], np.ones_like(t_s))
            scale = dict(breakaway=fam.F_ref, arrest=fam.v_ref, exit=fam.ell)
            for i in ("breakaway", "arrest", "exit"):
                g = fam.gamma(mode, i, x, mu_t).numpy() * scale[i]
                assert np.allclose(g, fam.guard_si(mode, i, t, delta, v, mu), rtol=1e-12, atol=1e-14)
        assert torch.equal(fam.reset("S", "breakaway", x, mu_t), x)
        assert np.array_equal(fam.h(x).numpy()[:, 0], d_s)


def test_gamma_dot_analytic_equals_autograd():
    """(a) The analytic gamma_dot of PinExtraction = the autograd default of HybridFamily
    (grad gamma . f), for all modes and guards, at random states, along the MuJoCo pull and
    at the endpoints of a PINN, with the default and with other scales."""
    worst = {}
    for kw in ({}, OTHER_SCALES):
        fam = family(**kw)
        tr = meas()["truth"]
        xs = [random_states(fam), torch.as_tensor(fam.scaled_state(tr["delta"], tr["v"], tr["t"]))]
        model = hp.HybridPINN(fam, pm.TRUE_GUARDS, mu_init=(0.4, 0.35), seed=3)
        model.set_jump_times(np.array([e[0] for e in meas()["events"]]) / fam.t_unit)
        with torch.no_grad():
            x0, x1 = model.endpoints()
        xs += [x0, x1, x1[0]]
        for mu in (torch.tensor([0.45, 0.30]), model.mu().detach(), torch.tensor([0.8, 0.1])):
            for mode in fam.modes:
                for i in ("breakaway", "arrest", "exit"):
                    for x in xs:
                        a = fam.gamma_dot(mode, i, x, mu)
                        b = hp.HybridFamily.gamma_dot(fam, mode, i, x, mu).detach()
                        assert a.shape == b.shape == x.shape[:-1]
                        err = float((a - b).abs().max() / (1.0 + b.abs().max()))
                        worst[(mode, i)] = max(worst.get((mode, i), 0.0), err)
    print("\n  max |analytic - autograd| / (1 + max |autograd|): "
          + ", ".join(f"{m}/{i} {e:.1e}" for (m, i), e in worst.items()))
    assert max(worst.values()) < 1e-13


# =============================================================================
# The model against the MuJoCo pull
# =============================================================================
def test_guards_along_mujoco():
    """(b) Along the noise-free MuJoCo trajectory (scaled units, mu = (0.45, 0.30)): the guards
    of the current MuJoCo mode stay >= 0 up to small violations (the breakaway: FrictionLaw
    switches 1.75 ms after the load reaches mu_s N; the exit: logged at the first physics
    step with x >= L, i.e. within one step of motion, v dt / ell = 0.0134); at each MuJoCo
    event the triggering guard is about 0 and its rate is negative."""
    fam = family()
    g = pm.guards_along_truth(fam)
    print()
    for ph in g["phases"]:
        print(f"  {ph['mode']} [{ph['start']:.4f}, {ph['end']:.4f}] " + "; ".join(
            f"{i}: min {r['min']:+.4e} at {r['t_min']:.5f} (interior {r['min_interior']:+.4e}, "
            f"{r['n_negative_rows']} rows < 0)" for i, r in ph["guards"].items()))
    for e in g["events"]:
        print(f"  event {e['time']:.4f} {e['guard']:9s}: gamma {e['gamma']:+.4e}, gamma_dot {e['gamma_dot']:+.4f} "
              f"(row before: {e['gamma_row_before']:+.4e}, {e['gamma_dot_row_before']:+.4f})")
    one_step = 0.55 * 2.5e-4 / fam.ell
    for ph in g["phases"]:
        for i, r in ph["guards"].items():
            if i == "breakaway":
                assert -cf.DELTA_TOL < r["min"] < 0 and r["n_negative_rows"] <= 8       # <= 2 ms
            elif i == "arrest":
                assert r["min"] > 0
            elif ph["end_event"] == "exit":
                assert -one_step < r["min"] < 0 and r["n_negative_rows"] == 1 and r["min_interior"] > 0
            else:
                assert r["min"] > 0.2
    for e in g["events"]:
        assert abs(e["gamma"]) < one_step and e["gamma_dot"] < -1.0


def test_reference_solution():
    """Structure S K S K S K S K R at (0.45, 0.30) and (0.4515, 0.302); at every event of the
    reference the triggering guard is 0 and decreasing, v = 0 in the stick phases; the first
    breakaway moves with mu_s and delta0 as N / F' and -k / F' (F' = dF/dt there); tighter
    tolerances change the event times by less than 1e-8 s."""
    fam = family()
    mj = np.array([e[0] for e in meas()["events"]])
    print()
    for mu in (pm.MU_TRUE, (0.4515, 0.302)):
        ref = pm.reference_solution(mu, fam=fam)
        assert ref["guards"] == pm.TRUE_GUARDS and "".join(ref["modes"]) == "SKSKSKSKR"
        err = pm.event_errors(ref["guards"], ref["taus"], meas()["events"])
        print(f"  mu = {mu}: events " + ", ".join(f"{t:.6f}" for t in ref["taus"]) + "; minus MuJoCo (ms) "
              + ", ".join(f"{1e3 * d:+.3f}" for d in err["per_event"]))
        assert -4e-3 < err["per_event"][0] < 0
        for (te, i), xm, m in zip(ref["events"], ref["x_minus"], ref["modes"]):
            gs = fam.guard_si(m, i, te, xm[0], xm[1], mu)
            x = torch.as_tensor(fam.scaled_state(xm[0], xm[1], te))
            assert abs(gs) < {"breakaway": 1e-8, "arrest": 1e-10, "exit": 1e-12}[i], (te, i, gs)
            assert float(fam.gamma_dot(m, i, x, torch.as_tensor(np.asarray(mu)))) < -1.0
        stick = ref["mode"] == "S"
        assert np.abs(ref["v"][stick]).max() < 1e-12
    s = pm.event_sensitivities(pm.MU_TRUE, fam=fam)
    t1 = s["events"][0][0]
    x = torch.as_tensor(fam.scaled_state(*pm.reference_solution(pm.MU_TRUE, np.array([t1]), fam=fam)["x_minus"][0], t1))
    Fdot = -float(fam.gamma_dot("S", "breakaway", x, torch.tensor(pm.MU_TRUE))) * fam.F_ref / fam.t_unit
    print(f"  d tau / d mu_s {np.round(s['d_mu_s'], 4).tolist()} s; d tau / d mu_k {np.round(s['d_mu_k'], 4).tolist()} s;"
          f" d tau / d delta0 {np.round(s['d_delta0'], 3).tolist()} s/m; first breakaway: N/F' = {fam.N / Fdot:.5f}, "
          f"-k/F' = {-fam.k / Fdot:.4f}")
    assert abs(s["d_mu_s"][0] - fam.N / Fdot) < 1e-4 * fam.N / Fdot
    assert abs(s["d_delta0"][0] + fam.k / Fdot) < 1e-4 * fam.k / Fdot
    assert abs(s["d_mu_k"][0]) < 1e-6
    tight = pm.reference_solution(pm.MU_TRUE, np.array([0.0]), fam=fam, rtol=1e-13, atol=(1e-16, 1e-14), max_step=1e-4)
    base = pm.reference_solution(pm.MU_TRUE, np.array([0.0]), fam=fam)
    assert np.max(np.abs(tight["taus"] - base["taus"])) < 1e-8
    assert mj.shape == base["taus"].shape


def test_phase_restarts():
    """Each phase started from MuJoCo's own state: the stick phases end 2.5-3.5 ms before
    MuJoCo's logged breakaway (FrictionLaw's 1.75 ms delay and the creep of the pin), the
    slips within 0.5 ms of MuJoCo's arrest / exit."""
    pr = pm.phase_restarts(pm.MU_TRUE, family())
    print("\n  phase restarts at (0.45, 0.30): " + ", ".join(
        f"{p['mode']}->{p['model_event'][1]} {1e3 * p['error']:+.3f} ms" for p in pr))
    for p in pr:
        assert p["model_event"][1] == p["mujoco_event"][1]
        if p["mode"] == "S":
            assert -3.5e-3 < p["error"] < -2.5e-3
        else:
            assert abs(p["error"]) < 5e-4


# =============================================================================
# (c) Defect floor for MuJoCo data
# =============================================================================
@functools.lru_cache(maxsize=None)
def floor_runs():
    from concurrent.futures import ProcessPoolExecutor
    runs = [pm.FLOOR_RUNS["mujoco_fixed_mu_fixed_tau"], pm.FLOOR_RUNS["mujoco_trained_mu_trained_tau"]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        return tuple(pool.map(pm._floor_task, runs))


def test_defect_floor():
    """(c) True structure, dense noise-free MuJoCo deflection (4 kHz) and the physics terms,
    settings of config.py (lambda_1 for 25 um, config.TRAIN): with mu = (0.45, 0.30) and the
    jump times at the MuJoCo events fixed, and with both trained (from these values).

    Reports the defect components and the rms misfit.  Asserted is only what the fit
    guarantees (finite values, fixed quantities unchanged, mu in M, the loss reduced by four
    orders of magnitude): whether the defect gets below DELTA_TOL is the finding, not a
    property of the code.  With the default scales and config.TRAIN it does not (see
    results/pin_model.json, written by pin_model.py --floor, for the numbers and the controls)."""
    if os.environ.get("PIN_SKIP_FLOOR"):
        print("\n  skipped (PIN_SKIP_FLOOR)")
        return
    fam = family()
    rms_tol = max(cf.KAPPA * pm.NOISE / fam.ell, cf.RMS_FLOOR)
    print()
    for r in floor_runs():
        d = r["defect"]
        print(f"  mu {'trained' if r['train_mu'] else 'fixed'}, tau {'trained' if r['train_tau'] else 'fixed'}: "
              f"delta {d['delta']:.3e} (init {d['init']:.2e}, flow {d['flow']:.2e}, jump {d['jump']:.2e}, "
              f"guard {d['guard']:.2e}, C {d['C']:.2e}, D {d['D']:.2e}); rms {d['rms']:.3e} = {1e6 * r['rms_m']:.2f} um "
              f"(tolerance {rms_tol:.2e}); mu {np.round(r['mu']['mu'], 5).tolist()}; max |tau - t_MuJoCo| "
              f"{1e3 * r['events']['max_abs']:.3f} ms; rel L2 delta {r['trajectory']['rel_L2_delta']:.2e}, "
              f"v {r['trajectory']['rel_L2_v']:.2e}; loss {r['loss_initial']:.3e} -> {r['loss']:.3e} "
              f"[{r['seconds']:.0f} s, {r['n_evals']} evaluations]")
        if d["delta"] > cf.DELTA_TOL or d["rms"] > rms_tol:
            print(f"    NOTE: not accepted by the test of Algorithm 1 (delta <= {cf.DELTA_TOL}, rms <= {rms_tol:.2e})")
        assert all(np.isfinite(v) for v in d.values())
        assert r["loss"] < 1e-4 * r["loss_initial"]
        assert r["events"]["match"]
        assert all(lo <= m <= hi for m, (lo, hi) in zip(r["mu"]["mu"], pm.MU_BOX))
        if not r["train_tau"]:
            assert r["events"]["max_abs"] < 1e-12
        if not r["train_mu"]:
            assert r["mu"]["max_rel"] < 1e-12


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
