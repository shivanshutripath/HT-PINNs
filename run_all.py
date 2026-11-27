"""Run every experiment of Section 5 and regenerate all results and tables.

    cd code && KMP_DUPLICATE_LIB_OK=TRUE python3 run_all.py

Each study is an independent script; they can also be run one by one (see README.md).
Every jump structure is trained once (one initialization).  Afterwards:
    KMP_DUPLICATE_LIB_OK=TRUE python3 make_figures.py && python3 make_tables.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIES = [
    "exp_forward.py",        # Section 5.1.1: forward problem, Theorem 1 constants, errors against the defect
    "exp_inverse.py",        # Section 5.1.2: inverse problem, the candidate of every J, 5 noise realizations
    "exp_baselines.py",      # Section 5.1.2: single smooth networks
    "exp_transfer.py",       # Section 5.1.3: transfer learning
    "exp_transfer_iters.py", # Section 5.1.3, Figure 6: iterations of the transfer runs
    "exp_parametric.py",     # Section 5.1.3: parametric surrogate and sensitivities
    "exp_inequalities.py",   # Appendix D: spurious candidate, one-sided penalties (needs exp_forward)
    "exp_data.py",           # Appendix D: number of samples and noise level
    "exp_architecture.py",   # Appendix D: width, depth, activation
    "pin_sim.py",            # Section 5.2: the MuJoCo pull (pin/pin_pull.npz)
    "pin_model.py",          # Section 5.2: model checks (results/pin_model.json)
    "exp_pin_forward.py",    # Section 5.2.1: forward problem of the pin, 14 jump structures
    "exp_pin.py",            # Section 5.2.2: Algorithm 1 on the pin, five noise realizations
    "exp_pin_ls.py",         # Section 5.2.2: least squares with the event-driven solution
    "exp_pin_surrogate.py",  # Section 5.2.3: parametric surrogate of the pin
    "exp_pin_variants.py",   # Appendix D: other state variables, resets and units of time
    "exp_pin_stage.py",      # Appendix D: the last training stage with 6000 instead of 12000 iterations
]

if __name__ == "__main__":
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    for script in STUDIES:
        path = os.path.join(HERE, script)
        if not os.path.exists(path):
            print(f"[skip] {script} not found")
            continue
        t0 = time.time()
        print(f"[run ] {script}", flush=True)
        subprocess.run([sys.executable, path], cwd=HERE, env=env, check=True)
        print(f"[done] {script} in {(time.time() - t0) / 60:.1f} min", flush=True)
