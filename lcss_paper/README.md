# Paper 1 (IEEE L-CSS): Hybrid-Time PINNs, discontinuity-aware learning of hybrid systems

Code, data and results for the paper

> **Hybrid-time PINNs: Discontinuity-Aware Physics-Informed Neural Networks for Learning Hybrid Dynamical Systems**
> Shivanshu Tripathi and Maziar Raissi, University of California, Riverside.
> Submitted to *IEEE Control Systems Letters* (L-CSS).

This folder reproduces every number, table and figure of the paper's numerical experiments (Section IV), and every result added in the revision (blue text in the revised paper).

> **Looking for the journal paper on surrogate modeling and error bounds?** That is a different paper, with its own code in [`../surrogate_paper`](../surrogate_paper). The two folders are independent.

> **Naming.** During development the method was called **DA-PINN** (discontinuity-aware PINN). In the paper it is called **HT-PINN**. The code keeps the old names: `dapinn.py`, the class `DAPINN`, and figure names such as `ball_dapinn.pdf` all refer to the HT-PINN of the paper.

---

## The idea in one paragraph

A hybrid system flows continuously and jumps at events, such as impacts or stick-slip transitions. One smooth network cannot follow a state jump: the closer it follows the jump, the larger its physics residual (Proposition 1 of the paper). An **HT-PINN** puts one small network on each flow interval of the hybrid time domain. It trains the networks, the jump times and the unknown physical parameters θ together, on the data and on the flow, guard and reset conditions of the known model. **Algorithm 1** enumerates the number of jumps J and the guard that ends each flow interval, and returns the first J whose loss falls below a tolerance ε.

<p align="center">
  <img src="media/hybrid_execution.png" width="720" alt="A hybrid trajectory on its hybrid time domain, with one network per flow interval">
</p>

## The two experiments

| | Bouncing ball (Section IV-A) | Press-fitted pin, robotic disassembly in MuJoCo (Section IV-B) |
|---|---|---|
| Unknown θ | restitution `e` (true 0.8) | friction `μs`, `μk` (true 0.45, 0.30) |
| Measured | height `h`, 50 samples, 1 cm noise | spring deflection `δ`, 1 kHz, 25 µm noise |
| Events found by Algorithm 1 | J = 4 impacts, for all 3 noise realizations | J = 8, modes `S K S K S K S K R` (the true sequence) |
| Event-time error | within 2 ms | within 1.1 ms (all 8 events) |
| θ estimated | ê = 0.7994 ± 0.0010 over 3 realizations | μs = 0.4495 (0.1 %), μk = 0.3052 (1.7 %) |
| Rel. L² error, **unmeasured** velocity | 8–14 % | 7.5 % |

![A gantry robot pulls a press-fitted pin out of its housing in MuJoCo. Right: the spring force and the displacement of the hook and the pin, drawn as the simulation runs.](media/pin_extraction.gif)

*The MuJoCo simulation (left), with the pulling force and the displacements (right). The pin sticks (blue) until the force reaches the static friction, slips (orange) for 17 ms, and sticks again. On the fourth slip it leaves the fit (green). Slips are shown 20× slower. Supplementary video (1 min, 1080p, with captions): [media/pin_extraction_video.mp4](media/pin_extraction_video.mp4).*

| Bouncing ball | Press-fitted pin |
|---|---|
| ![Bouncing ball: height, velocity and loss over J](bouncing_ball/figs/ball_dapinn.png) | ![Pin: spring force, pin speed and loss over J](pin_extraction/figs/pin_dapinn.png) |

---

## Installation

Python 3.13. The versions used for the paper are pinned:

```bash
git clone https://github.com/shivanshutripath/HT-PINNs.git
cd HT-PINNs/lcss_paper
pip install -r requirements.txt
```

`ffmpeg` is needed only for the MP4 videos. On macOS with conda, prefix commands with `KMP_DUPLICATE_LIB_OK=TRUE` if you get a duplicate OpenMP runtime error.

## Reproducing the paper

### Main results (Figures and Table I, HT-PINN rows)

```bash
python3 run_all.py            # everything below, about 25 min on 8 cores
```

or step by step:

```bash
cd pin_extraction
python3 pin_experiment.py --picture   # MuJoCo pull -> data/pin.npz                 (~1 s)
python3 make_media.py                 # GIF, MP4, force/displacement figure          (~15 s)
python3 make_submission_video.py      # 1-min supplementary video (1080p MP4)        (~75 s)
python3 dapinn_pin.py                 # HT-PINN + Algorithm 1 on the pin             (~7 min, 7 processes)
python3 dapinn_pin.py --plot-only     # table and figure from the saved results

cd ../bouncing_ball
python3 run_ball.py                   # HT-PINN + 2 single-network baselines, 3 seeds (~15 min)
python3 run_ball.py --plot-only       # table and figure from the saved results
```

### Revision experiments (blue text and Table I of the revised paper)

These answer the reviewers' questions. They import `dapinn.py`, `run_ball.py` and `dapinn_pin.py` without modifying them.

```bash
# bouncing ball: noise 2 / 5 cm, 25 samples, weights x0.1 / x10, evenly spaced initial jump times
cd bouncing_ball && python3 ball_variants.py --worker && python3 ball_variants.py --summary

# pin: 3 noise realizations, noise 50 / 100 um, 250 / 100 Hz, weights x0.1 / x10, evenly spaced initialization
cd ../pin_extraction && python3 pin_variants.py --workers 6 && python3 summarize_pin.py

# pin baselines of Table I
python3 pin_onenet.py run --seeds 0 1 2 --workers 7   # single network with mode switching (physics)
python3 pin_single.py run && python3 pin_single.py summary   # data-only network, stick-only network
python3 pin_fourier.py --workers 4                     # single network with Fourier features
python3 pin_budget.py --workers 6                      # longer training budget
cd ../model_based && python3 shooting.py all           # single shooting with event detection

# collect every number, write the comparison table, check the numbers quoted in the paper
cd .. && python3 make_table.py && python3 make_latex_table.py
python3 check_claims.py                     # optionally: python3 check_claims.py path/to/main.tex
```

All results are already stored in the `results/` folders, so `make_table.py` and `check_claims.py` run in seconds without any training.

**Reproducibility.** Seeds are fixed, PyTorch runs in double precision with deterministic algorithms, and every training uses one CPU thread. The MuJoCo pull is deterministic: `make_media.py` runs it twice and checks that both runs agree step for step. Trained values are reproduced exactly on the same machine and software, but only statistically across operating-system updates. For example, the J = 0 pin loss reproduces exactly (18.594), while the J = 8 loss is 4.05 in the original run and 3.76 in a rerun. `pin_paper.json` and `ball_paper.json` are copies of the original runs (`pin.json`, `ball.json`) that the revision scripts read, so they stay fixed when the main experiments are rerun.

---

## Where each result of the paper comes from

| Paper | Script | Result files |
|---|---|---|
| Bouncing ball figure, Section IV-A | `bouncing_ball/run_ball.py` | `bouncing_ball/results/ball.json`, `bouncing_ball/figs/ball_dapinn.pdf` |
| Ball: noise, samples, weights, initialization, guard/reset residuals | `bouncing_ball/ball_variants.py` | `bouncing_ball/results/variants/*.json` |
| MuJoCo cell and pull, force/displacement figure | `pin_extraction/pin_experiment.py`, `make_media.py` | `pin_extraction/data/pin.npz`, `media/` |
| Pin figure and HT-PINN row of Table I, Section IV-B | `pin_extraction/dapinn_pin.py` | `pin_extraction/results/pin.json`, `pin_extraction/figs/pin_dapinn.pdf` |
| Pin: 3 realizations, tolerance range, noise, sampling, weights, initialization | `pin_extraction/pin_variants.py`, `summarize_pin.py` | `pin_extraction/results/variants/*.json` |
| Table I, single network (physics) | `pin_extraction/pin_onenet.py` | `pin_extraction/results/onenet/seed*.json` |
| Table I, single network (data only) | `pin_extraction/pin_single.py` (task `b3`) | `pin_extraction/results/single/b3_s*.json` |
| Table I, shooting | `model_based/shooting.py` | `model_based/results/*.json` |
| Training budget, J = 0 aliasing (Section IV-B discussion) | `pin_extraction/pin_budget.py`, `pin_fourier.py` | `pin_extraction/results/budget/`, `pin_extraction/results/onenet/fourier_*.json` |
| Every number of the revision in one place | `make_table.py`, `make_latex_table.py`, `check_claims.py` | `results/summary_revision.json`, `results/table_compare.tex` |

## Repository layout

```
lcss_paper/
├── dapinn.py                 the method: interval networks, loss (data + flow + guard + reset),
│                             training (Adam, then L-BFGS), Algorithm 1
├── run_all.py                runs the main experiments in order
├── bouncing_ball/
│   ├── run_ball.py           ball family, HT-PINN, two single-network baselines, table, figure
│   ├── ball_variants.py      revision: sensitivity of Algorithm 1 on the ball
│   ├── results/              ball.json (every number), variants/, ball_table.tex
│   └── figs/                 ball_dapinn.pdf / .png
├── pin_extraction/
│   ├── scene_pin.xml         MuJoCo cell: table, 3-axis gantry robot, series-elastic puller
│   ├── device_pin.xml        housing and press-fitted pin (slide joint with friction)
│   ├── sim_utils.py          FrictionLaw (static > kinetic friction), engage(), motion profiles
│   ├── pin_experiment.py     robot program; records every physics step (4 kHz) -> data/pin.npz
│   ├── make_media.py         GIF, MP4 and force/displacement figure
│   ├── make_submission_video.py  1-min supplementary video
│   ├── dapinn_pin.py         pin family (modes S, K, R), Algorithm 1 in parallel, table, figure
│   ├── pin_variants.py       revision: noise, sampling, weights, initialization, 3 realizations
│   ├── summarize_pin.py      revision: one table of the variants
│   ├── pin_onenet.py         revision: Algorithm 1 with one network instead of one per interval
│   ├── pin_single.py         revision: data-only and stick-only single networks
│   ├── pin_fourier.py        revision: the single network with Fourier features
│   ├── pin_budget.py         revision: longer training of selected candidates
│   ├── data/pin.npz          the recorded pull, with hidden states and true events
│   ├── results/              pin.json (every number), variants/, onenet/, single/, budget/
│   └── figs/                 pin_dapinn.pdf / .png
├── model_based/
│   ├── shooting.py           revision: single shooting with event detection (ball and pin)
│   └── results/
├── make_table.py             revision: collects every number -> results/summary_revision.json
├── make_latex_table.py       revision: the comparison table -> results/table_compare.tex
├── check_claims.py           revision: checks the numbers quoted in the paper against the results
├── results/                  summary_revision.json, table_compare.tex
└── media/                    videos, GIF, cell picture, force/displacement figure
```

### Core API: `dapinn.py`

| Component | Description |
|---|---|
| `HybridFamily` | The known hybrid model: modes, flows, guards, resets, and the transition graph used by Algorithm 1 |
| `IntervalNet` | The small network of one flow interval (2 hidden layers of 32 tanh units) |
| `DAPINN` | The HT-PINN: one `IntervalNet` per flow interval, trainable jump times (Δ = T softmax(α)), θ, and the loss |
| `segment_init` | Initial jump times from an exact least-squares fit of J+1 quadratic segments (dynamic programming) |
| `train` | Adam, then L-BFGS, then L-BFGS with the jump times fixed |
| `algorithm1` | Algorithm 1: enumerate J and the guards, 3 starts per candidate, return the first J with loss < ε |

---

## Experiment details

### Bouncing ball

State `ξ = (h, v)`, one mode, flow `ḣ = v, v̇ = −g`, guard `h = 0`, reset `(h, v) ↦ (h, −e v)`. The ball is dropped from 1 m with `e = 0.8` and hits the ground four times in `T = 2.5 s`. Only the height is measured, at 50 random times with 1 cm noise. Unknown: `e`, the number of impacts, the impact times and the velocity. Weights λ₁ = λ₂ = λ₃ = 10, J_max = 6, ε = 10, `e` initialized at 0.5.

The two baselines each use **one smooth network** on `[0, T]`: a pure data fit, and a PINN with a penalty contact model. Neither can represent the velocity jumps.

### Robotic disassembly: extraction of a press-fitted pin

![The MuJoCo cell during the pull](media/pin_cell.png)

**The cell.** A gantry robot with three prismatic axes pulls a 50 g steel pin out of a housing through a **series-elastic puller**: a hook connected to the pin by a spring (k = 2000 N/m, c = 2 N s/m) that measures its own deflection δ. The hook rises at 20 mm/s. The interference fit presses on the pin with N = 40 N over L = 19.5 mm, with μs = 0.45 and μk = 0.30. Time step 0.25 ms.

**What is MuJoCo and what is Python.** MuJoCo simulates the robot axes, gravity, the friction constraint of the pin's slide joint, and the puller spring (a tendon). MuJoCo has one friction value per joint, so `FrictionLaw` in `sim_utils.py` switches it between μs N (pin at rest) and μk N (sliding), and sets it to 0 once the pin has left the fit. It also logs every switch as a true event, used only for evaluation.

**The hybrid model given to the HT-PINN.** State `ξ = (δ, v)`: the spring deflection (measured) and the pin velocity (not measured). The hook height `U(t)` comes from the robot's encoder, and the force is `F = kδ + c(U̇ − v)`.

| Mode | Flow | Guards → next mode |
|---|---|---|
| S (stick) | δ̇ = U̇ − v, m v̇ = 0 | breakaway: μs N − (F − mg) ≤ 0 → K |
| K (slip) | δ̇ = U̇ − v, m v̇ = F − mg − μk N | arrest: max(v, F − mg − μk N) ≤ 0 → S; exit: L − (U − δ) ≤ 0 → R |
| R (released) | δ̇ = U̇ − v, m v̇ = F − mg | none |

The resets are the identity. Known: m, k, c, N, L, g and U(t). Unknown: θ = (μs, μk) ∈ [0.2, 0.8] × [0.1, 0.6], initialized at (0.37, 0.24). Data: δ for T = 1.48 s at 1 kHz with 25 µm noise. Weights λ₁ = λ₂ = λ₃ = 1, J_max = 9, ε = 10, initial mode S.

### Settings shared by both experiments

Each flow interval has a network with two hidden layers of 32 tanh units and 64 collocation points. Every residual is divided by a tolerance (the noise level for the data, a prescribed accuracy for the physics), so a loss of order one means both are met, and ε = 10 is an order of magnitude above that. Each candidate is trained from three starts (two with perturbed jump times): 2000 Adam steps, then L-BFGS.

---

## Citation

```bibtex
@article{tripathi2026hybridtime,
  title   = {Hybrid-time {PINNs}: Discontinuity-Aware Physics-Informed Neural Networks
             for Learning Hybrid Dynamical Systems},
  author  = {Tripathi, Shivanshu and Raissi, Maziar},
  journal = {IEEE Control Systems Letters},
  note    = {Under review},
  year    = {2026}
}
```

## Acknowledgments

This material is based upon work supported in part by award NSF-CMMI-2618914.

## Contact

Shivanshu Tripathi, [strip008@ucr.edu](mailto:strip008@ucr.edu)
