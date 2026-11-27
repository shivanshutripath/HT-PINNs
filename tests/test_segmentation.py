"""Quick test of the fast segmentation (hpinn.segment_costs, segment_init_fast) against
hpinn.segment_init, which solves one least-squares problem per segment.

  * ball data of config.py (reference(), K = 40, noise 0.01, seeds 0..4, J = 0..6) and random
    data sets: the same break times (bitwise), and the same cost matrix (to roundoff; where
    segment_init's own lstsq loses digits, e.g. degree 3 with nearly coincident samples, the
    fast costs agree with a well-conditioned reference instead);
  * the fallback for K < (J+1) min_points, J = 0, and the reuse of one cost matrix for all J;
  * a long record (K = 1481 samples at 1 kHz of a stick-slip deflection signal with 25 um
    noise): timing for J = 9 and break times next to the events; slow and fast versions agree
    on the same signal subsampled to K = 149.

Random data sets use min_points >= degree + 2, so that every segment has a residual degree of
freedom: with min_points <= degree + 1, segments with at most degree + 1 samples are fitted
exactly, several splits can have zero cost, and the two versions may pick different ones of
these exact ties (each version's choice decided by roundoff).

Run (from the code directory), a few seconds:
    KMP_DUPLICATE_LIB_OK=TRUE python3 tests/test_segmentation.py
    KMP_DUPLICATE_LIB_OK=TRUE python3 -m pytest tests/test_segmentation.py -q -s
"""
import os
import sys
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402

import config as cf  # noqa: E402
import hpinn as hp  # noqa: E402

# stick-slip events of the pin pull (s from the start of the pull): breakaway, arrest, ..., exit
EVENTS = (0.5975, 0.6145, 0.8840, 0.9010, 1.1705, 1.1875, 1.4570, 1.4640)


def lstsq_costs(t, y, degree=2, min_points=4):
    """The cost matrix of segment_init (its loop, verbatim)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float).reshape(len(t), -1)
    K = len(t)
    tn = (t - t[0]) / max(t[-1] - t[0], 1e-12)
    V = np.vander(tn, degree + 1)
    cost = np.full((K, K), np.inf)
    for a in range(K):
        for b in range(a + min_points - 1, K):
            coef, *_ = np.linalg.lstsq(V[a:b + 1], y[a:b + 1], rcond=None)
            cost[a, b] = np.sum((V[a:b + 1] @ coef - y[a:b + 1]) ** 2)
    return cost


def reference_costs(t, y, degree=2, min_points=4):
    """Accurate costs: least squares with the basis ((t - t_a)/(t_b - t_a))^k of each segment
    a..b (well conditioned; segment_init's global basis loses digits on short segments)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float).reshape(len(t), -1)
    K = len(t)
    cost = np.full((K, K), np.inf)
    for a in range(K):
        for b in range(a + min_points - 1, K):
            V = np.vander((t[a:b + 1] - t[a]) / max(t[b] - t[a], 1e-300), degree + 1)
            coef, *_ = np.linalg.lstsq(V, y[a:b + 1], rcond=None)
            cost[a, b] = np.sum((V @ coef - y[a:b + 1]) ** 2)
    return cost


def stick_slip_signal(t, rate=0.02, d_break=9.225e-3, relax=0.004):
    """Spring deflection of a pin pulled at `rate` (m/s): linear rise while stuck, half-cosine
    drop during each slip, exponential relaxation after the exit (piecewise smooth)."""
    tb, ta, t_exit = EVENTS[0::2], EVENTS[1::2], EVENTS[-1]
    drop = rate * (tb[1] - ta[0])                     # the next stick phase rises back to d_break
    d = d_break - rate * (tb[0] - t)                  # first stick phase
    for i, b in enumerate(tb):
        slip_end = ta[i] if i < len(ta) else b + (ta[0] - tb[0])
        s = np.clip((t - b) / (slip_end - b), 0.0, 1.0)
        slip = d_break - 0.5 * drop * (1 - np.cos(np.pi * s))
        d = np.where(t >= b, slip, d)
        if i < len(ta):
            d = np.where(t >= ta[i], d_break - drop + rate * (t - ta[i]), d)
    s_exit = (t_exit - tb[-1]) / (ta[0] - tb[0])
    d_exit = d_break - 0.5 * drop * (1 - np.cos(np.pi * s_exit))
    return np.where(t >= t_exit, d_exit * np.exp(-(t - t_exit) / relax), d)


def long_record(noise=2.5e-5, seed=0):
    t = np.arange(1481) / 1000.0
    rng = np.random.default_rng(seed)
    return t, (stick_slip_signal(t) + noise * rng.standard_normal(len(t))).reshape(-1, 1)


def test_ball_data():
    ref = cf.reference()
    for seed in cf.SEEDS:
        t, y = hp.ball_data(ref, cf.K, cf.NOISE, seed=seed)
        cost = hp.segment_costs(t, y)
        B = lstsq_costs(t, y)
        f = np.isfinite(B)
        assert np.array_equal(np.isfinite(cost), f)
        assert np.max(np.abs(cost[f] - B[f]) / B[f]) < 1e-9
        for J in range(7):
            b0 = hp.segment_init(t, y, J)
            assert np.array_equal(hp.segment_init_fast(t, y, J), b0)
            assert np.array_equal(hp.segment_init_fast(t, y, J, cost=cost), b0)


def test_random_data():
    rng = np.random.default_rng(2026)
    for k in range(8):
        K = int(rng.choice([30, 45, 60]))
        degree = int(rng.choice([1, 2, 3]))
        min_points = degree + 2 + int(rng.integers(0, 2))
        m = 1 + k % 2
        t = np.linspace(0.0, 2.0, K) if k % 3 == 0 else np.sort(rng.uniform(0.0, 2.0, K))
        y = np.cumsum(rng.standard_normal((K, m)), 0) + 0.1 * rng.standard_normal((K, m))
        cost = hp.segment_costs(t, y, degree, min_points)
        B = lstsq_costs(t, y, degree, min_points)
        R = reference_costs(t, y, degree, min_points)
        f = np.isfinite(B)
        assert np.array_equal(np.isfinite(cost), f) and np.array_equal(np.isfinite(R), f)
        assert np.max(np.abs(cost[f] - R[f]) / R[f]) < 1e-10     # accurate
        assert np.max(np.abs(cost[f] - B[f]) / B[f]) < 1e-5      # = segment_init's costs, to their accuracy
        for J in range(6):
            b0 = hp.segment_init(t, y, J, degree=degree, min_points=min_points)
            assert np.array_equal(hp.segment_init_fast(t, y, J, degree=degree, min_points=min_points), b0), (k, J)


def test_fallback_and_cost_reuse():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0.0, 1.0, 10))
    y = rng.standard_normal(10)
    for J in range(5):                                # K = 10 < (J+1) 4 for J >= 2: evenly spaced times
        assert np.array_equal(hp.segment_init_fast(t, y, J), hp.segment_init(t, y, J))
    assert hp.segment_init_fast(t, y, 0).shape == (0,)
    t, y = long_record()
    cost = hp.segment_costs(t, y)
    for J in (1, 4, 8):
        assert np.array_equal(hp.segment_init_fast(t, y, J, cost=cost), hp.segment_init_fast(t, y, J))


def test_long_record():
    t, y = long_record()
    t0 = time.perf_counter()
    cost = hp.segment_costs(t, y)
    t_cost = time.perf_counter() - t0
    t0 = time.perf_counter()
    breaks = {J: hp.segment_init_fast(t, y, J, cost=cost) for J in range(10)}
    t_dp = time.perf_counter() - t0
    t0 = time.perf_counter()
    b9 = hp.segment_init_fast(t, y, 9)
    t_9 = time.perf_counter() - t0
    print(f"\n  K = {len(t)}: segment_costs {t_cost:.3f} s, dynamic program for J = 0..9 {t_dp:.3f} s, "
          f"segment_init_fast(J = 9) from scratch {t_9:.3f} s")
    print(f"  J = 8 breaks {np.round(breaks[8], 4).tolist()}\n  events      {list(EVENTS)}")
    assert np.array_equal(b9, breaks[9]) and t_9 < 20.0
    assert np.max(np.abs(breaks[8] - np.array(EVENTS))) < 3e-3
    ts, ys = t[::10], y[::10]                          # K = 149: the slow version is quick enough
    for J in (2, 5, 8):
        assert np.array_equal(hp.segment_init_fast(ts, ys, J), hp.segment_init(ts, ys, J))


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
