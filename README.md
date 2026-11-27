# Code for Section 5 (Numerical Experiments)

Physics-informed neural networks for hybrid dynamical systems (HT-PINN): one network per flow
interval, trainable jump times, the loss (13)-(15), the defect (16)-(17), structure inference by
enumeration with the acceptance test (Algorithm 1), and the parametric surrogate of Section 3.5.
Every number, table and figure of Section 5 and Appendix D is produced by the scripts below.

## Setting

Every jump structure is trained **once**, from one initialization:

* inverse problem: jump times from the segmentation of the data (`hpinn.segment_init`),
  `mu = MU_INIT`, Xavier weights with a fixed seed;
* forward problem (no data, `mu = mu*` fixed): jump times equally spaced in (0, T) for the ball;
  for the pin, whose flow intervals have very different lengths, the networks are trained one
  flow interval at a time (time marching, `exp_pin_forward.py`).

Algorithm 1 (`hpinn.infer_structure`) trains one candidate per jump structure for
J = 0, 1, ... and returns the accepted candidate with the smallest defect at the first J that
has one, or `None` if no structure with at most `J_max` jumps is accepted. The inverse
experiments are repeated for five noise realizations (`config.SEEDS`).

## Requirements

Python 3.13, numpy 2.4, scipy 1.17, torch 2.9 (CPU, double precision), matplotlib 3.10.
On macOS with conda, set `KMP_DUPLICATE_LIB_OK=TRUE` (duplicate OpenMP runtime).

## Files

| File | Content |
|---|---|
| `hpinn.py` | The method: `HybridFamily`/`BouncingBall` (the known family H_mu), `BallReference` (exact solution), `BatchedMLP` (the J+1 interval networks, with the time derivative propagated in closed form), `HybridPINN` (loss, defect, prediction), `segment_init` (initial jump times), `segment_costs`/`segment_init_fast` (the same initial jump times for long records, one cost matrix for all J), `train` (Adam, L-BFGS, L-BFGS with tau fixed), `accept` and `infer_structure` (Algorithm 1), `ball_errors` (errors of Theorem 1), `ParametricHybridPINN` (Section 3.5). `HybridFamily.time_index` marks a component of xi that is the time itself (t' = 1, for systems driven by a measured input); `HybridPINN` inserts it exactly instead of learning it. |
| `config.py` | All settings of Table 1 (system, data, networks, weights, training, acceptance); noise level `NOISE = 0.05` m. |
| `exp_forward.py` | Section 5.1.1, forward problem: one candidate for J = 0..6, the constants of Theorem 1, errors against the defect (widths 8, 16, 32, 64). |
| `exp_inverse.py` | Section 5.1.2, inverse problem: the candidate of every J = 0..6, five noise realizations, least squares with the exact solution. |
| `exp_inequalities.py` | Appendix D (inequality conditions): spurious triple-jump candidate, one-sided penalties. |
| `exp_baselines.py` | Section 5.1.2 (comparison with single smooth networks): data-only network, compliant-contact PINN, compliant ODE. |
| `exp_data.py` | Appendix D (data and networks): number of samples and noise level (`--report` rebuilds the summary from saved runs). |
| `exp_architecture.py` | Appendix D (data and networks): width, depth, activation (one training per network). |
| `exp_transfer.py` | Section 5.1.3: transfer learning (cold start, warm start with Adam + L-BFGS, warm start with L-BFGS only), at noise 1 cm (`NOISE_T`); `--noise 0.05` writes a separate run to `results/transfer_noise0.05.json`; `--report` rebuilds the summaries. |
| `exp_transfer_iters.py` | Section 5.1.3, Figure 6: reruns the 1 cm transfer runs with an iteration counter (Adam steps + L-BFGS iterations; `exp_transfer.py` counts loss evaluations, incl. the line search), checks that every rerun reproduces `results/transfer.json`, and writes `results/transfer_iters.json`, which `make_figures.py --only transfer` plots. |
| `exp_parametric.py` | Section 5.1.3: parametric surrogate, sensitivities, cost. |
| `pin/`, `pin_sim.py` | Section 5.2, the MuJoCo pin extraction (the robotic-disassembly example): `pin/scene_pin.xml`, `pin/device_pin.xml` and `pin/sim_utils.py` are the cell of the earlier paper (unchanged physics); `pin_sim.py` runs the pull (MuJoCo 3.14, about 1 s) and records every physics step with all signals at the same state into `pin/pin_pull.npz` (plus `results/pin_sim.json`). |
| `pin_model.py` | The pin as a family of hybrid systems: `measurements(seed)` (1 kHz deflection data, the 4 kHz truth, the MuJoCo events), `HookInput` (C^2 spline of the measured hook height U(t)), `PinLift` (the family of the paper: state (x, v, t), where the lift x is q in the paper, resets v = 0 at breakaway and arrest, output U(t) - x, natural units L, omega L, k L, where L is L_fit in the paper), `PinExtraction` (the same model with the deflection as state; used by `reference_solution`, the event-driven solution), error helpers. `KMP_DUPLICATE_LIB_OK=TRUE python3 pin_model.py` writes model checks to `results/pin_model.json`. |
| `exp_pin.py` | Section 5.2.2, inverse problem of the pin: Algorithm 1 on the pin (J = 0..9 for the first noise realization, 0..8 for the others; one candidate per jump structure; two training stages, see the docstring; the second stage has `N2 = 12000` L-BFGS iterations), five noise realizations, 7 processes, about 1.3 h on an Apple M2 (8.5 core-hours). Writes `results/pin.json`, `results/pin_records.jsonl` (one line per trained candidate), `results/pin_curves.npz` and `results/pin_ckpt/`. `--report` rebuilds the summaries from the records without training. |
| `exp_pin_forward.py` | Section 5.2.1, forward problem of the pin (`mu = mu*`, recorded hook height, no data): one candidate for each of the 14 jump structures with J <= 9. Training by time marching (`MarchingPINN`, `march`: network j and the jump time tau_{j+1} are trained alone, from the reset of the end state of network j-1 until the triggering guard vanishes), then all networks together with the jump times fixed. Errors against the event-driven solution of the model. Writes `results/pin_forward.json`, `pin_forward_records.jsonl`, `pin_forward_curves.npz`, `pin_forward_ckpt/` (6 processes, about 20 min). Options for the comparisons of Appendix D: `--no-march --init equal` (all intervals together from equally spaced jump times), `--free-tau` (jump times trained in the last stage), with `--only-true --tag <name>`. |
| `exp_pin_surrogate.py` | Section 5.2.3, parametric surrogate of the pin for the kinetic friction coefficient mu_k in [0.295, 0.305] (`PinSurrogate`: networks with the inputs (u, mu_k), one small network per jump time, the known time inserted exactly), with the commanded hook motion U(t) = 20 mm/s t and the horizon 1.33 s. Time marching for 11 training values at once, then all networks together with the jump times fixed, for 21 training values. Writes `results/pin_surrogate.json`, `pin_surrogate_curves.npz`, `pin_surrogate_ckpt/` (one process, about 30 min). Earlier runs kept for the record in `results/pin_surrogate_recorded/` (recorded hook height), `results/pin_surrogate_range029_031/` (wider range) and `results/pin_surrogate_len16x2/` (larger jump-time networks). |
| `exp_pin_stage.py` | Appendix D: the correct structure of every noise realization with a last stage of 6000 iterations instead of 12000 (one of five is then not accepted); `results/pin_stage/N6000.json` (about 10 min, 5 processes). |
| `exp_pin_variants.py` | Appendix D: the correct structure of the first realization with the deflection as state variable, with identity resets, with both, and with the schedule of Table 1 in seconds; `results/pin_variants/*.json` (about 20 min, 4 processes). |
| `exp_pin_ls.py` | Section 5.2.2: output-error least squares with the event-driven solution of the pin model, from many starting points, and maps of the misfit; `results/pin_ls.json`, `results/pin_ls_map.npz` (about 25 min, one process). |
| `pin_tune.py` | Development tool, not part of the pipeline: single trainings of a pin candidate with other units, budgets and initializations. |
| `run_all.py` | Runs all studies in sequence. |
| `plotstyle.py` | Figure style: the Okabe-Ito colors, one color per network of the HT-PINN (blue, orange, green, ... for networks 0, 1, 2, ...), the exact solution or the simulation as a thin black dashed line on top, data as gray dots, the accepted or correct structure as a light-yellow band. The figures drawn in LaTeX use the same colors (`htblue`, ..., `htband` in `../paper/figures/figcolors.tex`). |
| `make_figures.py` | Makes the figures of Section 5 and Appendix D from the saved results, at their printed size, into `../paper/figures`. Trains nothing. The two-panel figures are drawn in LaTeX with pgfplots and the shared style `figplots.tex` (axes of 5.8 cm x 3.8 cm, 8 pt labels): `ball_transfer.tex`, `ball_surrogate.tex` (Section 5.1.3), `pin_forward.tex` (5.2.1), `pin_search.tex`, `pin_trajectory.tex` (5.2.2), `pin_surrogate.tex` (5.2.3), and `fig2_forward.tex`, `fig4_inverse_search.tex` (5.1.1, 5.1.2). For each of them this script writes the data file `<name>_data.tex` and compiles the figure alone, through `standalone.tex`, into `<name>.pdf` (and a PNG with `--png`), which the paper includes; this needs `pdflatex`, and Ghostscript for the PNG. Figure 1 (`fig1_htpinn.tex`) is compiled the same way (`--only htpinn`). The other figures (trajectories of the ball, single networks, Appendix D) are drawn with matplotlib. |
| `make_tables.py` | Writes or copies every table of the paper into `../paper/tables` from the saved results. |
| `tests/` | `test_time_component.py` (the known time component, on a forced ball bouncing on a moving floor; about 15 s), `test_segmentation.py` (fast vs reference segmentation; a few seconds) and `test_pin_model.py` (the pin model). Run `KMP_DUPLICATE_LIB_OK=TRUE python3 -m pytest tests -q`, or each file with `python3`. |

Outputs: `results/*.json` (all numbers, with the settings and library versions),
`results/table_*.tex` (tables), `results/logs/` (run logs). The experiment scripts draw no
figures; `make_figures.py` is the only place where figures are made.

## Reproducing

    cd code
    KMP_DUPLICATE_LIB_OK=TRUE python3 run_all.py        # all studies, about 13 core-hours in total

    KMP_DUPLICATE_LIB_OK=TRUE python3 make_figures.py   # figures of the paper, from results/ (about 10 s)
    python3 make_tables.py                              # tables of the paper

The pin extraction of Section 5.2 alone (MuJoCo 3.14 is needed only for `pin_sim.py`):

    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_sim.py                       # the MuJoCo pull, about 1 s
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_forward.py --workers 6   # forward problem, 14 jump structures, about 20 min
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin.py --workers 7           # inverse problem: Algorithm 1, 5 realizations, about 1.3 h
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_surrogate.py             # parametric surrogate, about 30 min
    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_model.py                     # model checks, results/pin_model.json
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_ls.py                    # least squares, about 25 min
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_variants.py              # Appendix D variants, about 20 min
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_stage.py                 # Appendix D, last stage of 6000 iterations, about 10 min
    KMP_DUPLICATE_LIB_OK=TRUE python3 make_figures.py --only pin_forward pin_search pin_trajectory pin_surrogate
    python3 make_tables.py --only pin

Each study uses a small process pool with one thread per process; all seeds are fixed, and a
rerun on the same machine reproduces the stored numbers. Timings in the paper were measured on
an Apple M2 shared by several studies and are indicative.

## Notes

* The exact solution (`BallReference`) is used only to evaluate errors and for the least-squares
  reference estimator, never to train or initialize a network, except in `exp_inequalities.py`,
  which deliberately starts from the spurious configuration of Appendix B.
* `HybridPINN.state_dict()` contains the data buffers `t_data`, `y_data`; to warm-start on new data,
  copy only the parameters (as `exp_transfer.py` does).
* `segment_init` needs at least four samples per segment; with sparser data it falls back to jump times
  equally spaced in (0, t_K), where t_K is the last sampling time (see Appendix D).
* `segment_init_fast` returns the break times of `segment_init` (same costs, fallback and dynamic
  program) with the costs of all segments from sequential QR updates: for K = 1481 samples about 0.2 s
  per J instead of about 21 s; `infer_structure(..., fast_segmentation=True)` uses it. The ball
  studies use `segment_init`.
* `exp_data.py` and `exp_baselines.py` cache finished runs (`results/data_parts/`,
  `results/baselines_runs/`); delete the cache to train again.
