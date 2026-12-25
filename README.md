# HT-PINNs: Hybrid-Time Physics-Informed Neural Networks

Hybrid dynamical systems flow continuously and jump at discrete events, such as impacts or stick-slip transitions. A standard PINN uses one smooth network in time and cannot follow a state jump. **HT-PINNs** put one network on each flow interval of the hybrid time domain, and train the networks together with the jump times and the unknown physical parameters.

This repository holds the code of **two separate papers** on HT-PINNs, by Shivanshu Tripathi and Maziar Raissi (University of California, Riverside). Each paper has its own folder, with its own code, data, results, requirements and README. The folders are independent (neither imports from the other), so pick the one for the paper you are reading.

| Folder | Paper | Venue | What it contains |
|---|---|---|---|
| [**`lcss_paper/`**](lcss_paper) | **Hybrid-time PINNs: Discontinuity-Aware Physics-Informed Neural Networks for Learning Hybrid Dynamical Systems** | IEEE Control Systems Letters (L-CSS), under review | The HT-PINN and Algorithm 1 (search over the number of jumps and the guards). Bouncing ball and MuJoCo pin extraction. Baselines added in the revision: single networks and single shooting. |
| [**`surrogate_paper/`**](surrogate_paper) | **Physics-Informed Neural Networks for Hybrid Dynamical Systems: Inversion, Surrogate Modeling, and Error Bounds** | Journal paper | The defect and its error bounds, forward and inverse problems, transfer learning, and parametric surrogates over a range of parameters. Same two examples, with longer studies and an appendix of ablations. |

```
HT-PINNs/
├── lcss_paper/          Paper 1, IEEE L-CSS: HT-PINNs and Algorithm 1
│   ├── dapinn.py        the method (developed under the name DA-PINN)
│   ├── bouncing_ball/
│   ├── pin_extraction/  MuJoCo cell, recorded pull, experiments
│   ├── model_based/     single-shooting baseline
│   └── README.md
└── surrogate_paper/     Paper 2, journal: inversion, surrogate modeling, error bounds
    ├── hpinn.py         the method, with the defect and the parametric surrogate
    ├── exp_*.py         one script per study
    ├── pin/             MuJoCo cell (copied from lcss_paper) and recorded pull
    └── README.md
```

## How the two papers relate

- The **L-CSS paper** introduces the HT-PINN. It shows that one smooth network cannot follow a state jump, puts one network on each flow interval with trainable jump times, and gives **Algorithm 1**, which finds the number of jumps and the sequence of modes by enumeration with a loss tolerance. It is tested on a bouncing ball and on a robot pulling a press-fitted pin out of a housing in MuJoCo.
- The **surrogate paper** builds on it with a **defect** that measures how far a candidate is from a true solution, inequality conditions included. It proves that a small defect gives the correct jump structure and bounds the errors in the jump times and the trajectory. It adds transfer learning and **parametric surrogates** that predict trajectories and event times over a range of parameters. Its implementation (`hpinn.py`) is new; only the MuJoCo cell is shared.

## Quick start

```bash
git clone https://github.com/shivanshutripath/HT-PINNs.git
cd HT-PINNs/lcss_paper        # or: cd HT-PINNs/surrogate_paper
```

Then follow the README of that folder. Both use Python 3.13 and PyTorch 2.9 on the CPU in double precision. MuJoCo 3.14 is needed only to regenerate the pin simulation, whose recording is included.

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
