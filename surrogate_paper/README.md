# Paper 2 (journal): Inversion, surrogate modeling and error bounds with HT-PINNs

Code for the paper

> **Physics-Informed Neural Networks for Hybrid Dynamical Systems: Inversion, Surrogate Modeling, and Error Bounds**
> Shivanshu Tripathi and Maziar Raissi, University of California, Riverside

The scripts here produce every number, table and figure in Section 5 (Numerical Experiments) and Appendix D of the paper.

> **Looking for the IEEE L-CSS paper** *Hybrid-time PINNs: Discontinuity-Aware Physics-Informed Neural Networks for Learning Hybrid Dynamical Systems*? Its code is in [`../lcss_paper`](../lcss_paper). This paper extends that one with the defect, error bounds, transfer learning and parametric surrogates. It has its own implementation (`hpinn.py`) and does not import from `../lcss_paper`. Only the MuJoCo cell in `pin/` is copied from `../lcss_paper/pin_extraction`.

---

## Overview

A hybrid dynamical system evolves continuously and jumps at state-dependent events, for example impacts or stick-slip transitions. A standard PINN uses one smooth network, so the closer it follows a jump, the larger its physics residual has to be.

**HT-PINNs** put the *hybrid time domain* into the architecture:

- **One network per flow interval.** Each mode gets its own network, so jumps are exact discontinuities.
- **Trainable jump times.** The jump times $\tau_1 < \dots < \tau_J$ are trained jointly with the network weights and the unknown physical parameters $\mu$.
- **Structure inference via the defect.** The number of jumps and their triggering guards are enumerated (Algorithm 1). A candidate is accepted when it fits the data **and** has a small *defect*, which measures how far it is from a true solution, inequality conditions included.
- **Guarantees.** Zero defect characterizes solutions. A small enough defect implies the correct jump structure and bounds the errors in the jump times and the trajectory. Under identifiability, a vanishing defect and data misfit imply convergence to the true parameters.
- **Parametric surrogates.** Networks that take $\mu$ as an input, plus a small network for the jump times $\tau(\mu)$, predict trajectories and event times over a whole range of parameters.

<p align="center">
  <img src="assets/fig1_htpinn.png" width="820" alt="HT-PINN architecture">
</p>
<p align="center"><em>(a) The architecture for the forward and inverse problems. (b) One network per flow interval, with trainable jump times. (c) The parametric surrogate.</em></p>

## Examples in the paper

| Example | What is shown |
|---|---|
| **Bouncing ball** (Section 5.1) | Recovers the impact times from noisy measurements. Estimates the restitution coefficient as accurately as a least-squares fit of the exact solution. The defect selects the number of impacts where the loss alone cannot; single-network baselines fail. Transfer learning and a parametric surrogate of the impact times. |
| **Robotic disassembly, pin extraction** (Section 5.2) | A MuJoCo simulation of a press-fitted pin that sticks and slips repeatedly before it leaves its fit. HT-PINNs find the number of jumps and the guard that ends each slip, and estimate the jump times and the static and kinetic friction coefficients. |

<p align="center">
  <img src="assets/pin_search.png" width="820" alt="Structure search for the pin extraction">
</p>
<p align="center"><em>Algorithm 1 on the pin. Only the correct structure (8 jumps, stick-slip ×4, then release) passes both the defect and the data-misfit tolerances.</em></p>

---

## Installation

The experiments use **Python 3.13**, **PyTorch 2.9** (CPU, double precision), NumPy 2.4, SciPy 1.17 and Matplotlib 3.10. **MuJoCo 3.14** is needed only to regenerate the pin simulation (`pin_sim.py`). The recorded simulation is already in `pin/pin_pull.npz`.

```bash
git clone https://github.com/shivanshutripath/HT-PINNs.git
cd HT-PINNs/surrogate_paper
pip install "torch>=2.9" "numpy>=2.4" "scipy>=1.17" "matplotlib>=3.10" pytest
pip install "mujoco>=3.14"   # optional, only for pin_sim.py
```

> **macOS / conda:** set `KMP_DUPLICATE_LIB_OK=TRUE` to avoid the duplicate OpenMP runtime error. Every command below does this.

## Quick start

Run the tests:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 -m pytest tests -q
```

Rebuild the figures and tables of the paper from the stored results. This trains nothing:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 make_figures.py   # about 10 s
python3 make_tables.py
```

`make_figures.py` and `make_tables.py` write to `../paper/figures` and `../paper/tables` (relative to this folder); choose another folder with `--out`. The figures drawn with pgfplots also need `pdflatex`, plus Ghostscript for `--png`.

## Reproducing all experiments

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 run_all.py        # every study, about 13 core-hours in total
```

Or run the studies one at a time. For example, the pin extraction of Section 5.2:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 pin_sim.py                       # MuJoCo pull, about 1 s
KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_forward.py --workers 6   # forward problem, 14 jump structures, about 20 min
KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin.py --workers 7           # inverse problem (Algorithm 1), 5 realizations, about 1.3 h
KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_surrogate.py             # parametric surrogate, about 30 min
KMP_DUPLICATE_LIB_OK=TRUE python3 pin_model.py                     # model checks
KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_ls.py                    # least-squares comparison, about 25 min
KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_variants.py              # Appendix D variants, about 20 min
KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_stage.py                 # Appendix D, shorter last stage, about 10 min
KMP_DUPLICATE_LIB_OK=TRUE python3 make_figures.py --only pin_forward pin_search pin_trajectory pin_surrogate
python3 make_tables.py --only pin
```

All seeds are fixed, so a rerun on the same machine reproduces the stored numbers. Each study uses a small process pool with one thread per process. The timings were measured on an Apple M2 shared by several studies, so treat them as approximate.

---

## Repository structure

```
surrogate_paper/
├── hpinn.py              # the method: HT-PINN, loss, defect, training, Algorithm 1, parametric surrogate
├── config.py             # all settings of Table 1 (system, data, networks, weights, training, acceptance)
├── exp_*.py              # one script per study of Section 5 / Appendix D
├── pin/                  # MuJoCo scene, device model, utilities and the recorded pull (pin_pull.npz)
├── pin_sim.py            # runs the MuJoCo pin extraction
├── pin_model.py          # the pin as a family of hybrid systems
├── make_figures.py       # every figure of the paper, from results/
├── make_tables.py        # every table of the paper, from results/
├── plotstyle.py          # shared figure style (Okabe-Ito colors, one color per network)
├── run_all.py            # runs all studies in sequence
├── tests/                # unit tests
└── results/              # all stored outputs: JSON numbers, LaTeX tables, checkpoints, logs
```

### Core method: `hpinn.py`

| Component | Description |
|---|---|
| `HybridFamily`, `BouncingBall` | The known family of hybrid systems $\mathcal{H}_\mu$. `time_index` marks a state component that is time itself (for systems driven by a measured input), which `HybridPINN` inserts exactly instead of learning it. |
| `BallReference` | Exact solution of the bouncing ball. Used only to evaluate errors. |
| `BatchedMLP` | The $J+1$ interval networks, batched, with the time derivative propagated in closed form. |
| `HybridPINN` | Loss (13)–(15), defect (16)–(17), prediction. |
| `segment_init`, `segment_init_fast` | Initial jump times from a segmentation of the data. The fast version uses QR updates: about 0.2 s instead of about 21 s per $J$ for 1481 samples. |
| `train` | Adam, then L-BFGS, then L-BFGS with $\tau$ fixed. |
| `accept`, `infer_structure` | The acceptance test and Algorithm 1. |
| `ball_errors` | The errors of Theorem 1. |
| `ParametricHybridPINN` | The parametric surrogate (Section 3.5). |

### Experiments

| Script | Paper | Content |
|---|---|---|
| `exp_forward.py` | §5.1.1 | Forward problem: candidates for $J = 0..6$, the constants of Theorem 1, error against defect (widths 8–64) |
| `exp_inverse.py` | §5.1.2 | Inverse problem: candidates for $J = 0..6$, five noise realizations, least-squares reference |
| `exp_baselines.py` | §5.1.2 | Single smooth networks: data-only, compliant-contact PINN, compliant ODE |
| `exp_transfer.py` | §5.1.3 | Transfer learning: cold start against warm starts (`--noise 0.05` for the 5 cm run) |
| `exp_transfer_iters.py` | §5.1.3, Fig. 6 | Iteration counts of the transfer runs |
| `exp_parametric.py` | §5.1.3 | Parametric surrogate of the ball, sensitivities, cost |
| `exp_pin_forward.py` | §5.2.1 | Pin forward problem: 14 jump structures, time marching (`--no-march --init equal`, `--free-tau` for Appendix D) |
| `exp_pin.py` | §5.2.2 | Pin inverse problem: Algorithm 1 for $J = 0..9$, five noise realizations (`--report` rebuilds the summaries) |
| `exp_pin_ls.py` | §5.2.2 | Output-error least squares with the event-driven solution, multi-start, misfit maps |
| `exp_pin_surrogate.py` | §5.2.3 | Pin surrogate over the kinetic friction coefficient $\mu_k \in [0.295, 0.305]$ |
| `exp_inequalities.py` | App. D | Spurious triple-jump candidate, one-sided penalties |
| `exp_data.py` | App. D | Number of samples and noise level |
| `exp_architecture.py` | App. D | Width, depth, activation |
| `exp_pin_stage.py` | App. D | Last training stage of 6000 instead of 12000 iterations |
| `exp_pin_variants.py` | App. D | Deflection as the state variable, identity resets, units of time |
| `pin_tune.py` | n/a | Development tool, not part of the pipeline |

### Outputs: `results/`

- `*.json`: all reported numbers, saved with the settings and library versions that produced them
- `table_*.tex`: the LaTeX tables included in the paper
- `*_ckpt/`, `models*/`: trained network checkpoints
- `logs/`: run logs

The experiment scripts draw no figures. `make_figures.py` is the only place where figures are made.

---

## Implementation notes

- **Every jump structure is trained once, from one initialization.** In the inverse problem the initial jump times come from a segmentation of the data, with $\mu$ = `MU_INIT` and Xavier weights from a fixed seed. In the forward problem (no data, $\mu = \mu^*$) the ball uses equally spaced jump times. The pin's flow intervals differ widely in length, so it is trained one interval at a time (time marching).
- **Algorithm 1** (`infer_structure`) trains one candidate per jump structure for $J = 0, 1, \dots$. It returns the accepted candidate with the smallest defect at the first $J$ that has one, or `None` if no structure with at most `J_max` jumps is accepted.
- **The exact solution is never used for training or initialization.** It serves only for evaluation and for the least-squares reference. The one exception is `exp_inequalities.py`, which deliberately starts from the spurious configuration of Appendix B.
- **Warm starts.** `HybridPINN.state_dict()` contains the data buffers `t_data` and `y_data`. To warm-start on new data, copy only the parameters, as `exp_transfer.py` does.
- **Sparse data.** `segment_init` needs at least four samples per segment. With sparser data it falls back to jump times equally spaced in $(0, t_K)$.
- **Caching.** `exp_data.py` and `exp_baselines.py` cache finished runs in `results/data_parts/` and `results/baselines_runs/`. Delete the cache to train again.
- **Pin simulation.** `pin/scene_pin.xml`, `pin/device_pin.xml` and `pin/sim_utils.py` are the robotic-disassembly cell of the L-CSS paper ([`../lcss_paper/pin_extraction`](../lcss_paper/pin_extraction)), with the physics unchanged. `pin_sim.py` fixes a one-physics-step offset between some of the signals in the original recording, so `pin/pin_pull.npz` is not identical to `../lcss_paper/pin_extraction/data/pin.npz`. The simulated trajectory itself is unchanged, and `pin_sim.py` compares the two recordings (check f).

## Citation

If you use this code, please cite:

```bibtex
@article{tripathi2026htpinns,
  title   = {Physics-Informed Neural Networks for Hybrid Dynamical Systems:
             Inversion, Surrogate Modeling, and Error Bounds},
  author  = {Tripathi, Shivanshu and Raissi, Maziar},
  year    = {2026}
}
```

## Acknowledgments

This material is based upon work supported in part by award NSF-CMMI-2618914.

## Contact

Shivanshu Tripathi, [strip008@ucr.edu](mailto:strip008@ucr.edu)
