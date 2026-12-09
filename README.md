# SAWM — Safety-Aware World Model

**SAWM: A Safety-Aware World Model for Predictive Physical Risk and Contextual Harm Avoidance in Human–Robot Interaction**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![MuJoCo 4.0+](https://img.shields.io/badge/MuJoCo-4.0%2B-0077b6.svg)](https://mujoco.org/)
[![Tests: 89 Passing](https://img.shields.io/badge/Tests-89%20Passing-brightgreen.svg)](#automated-testing)

SAWM is a simulation-based predictive robotic safety research prototype for a 7-DOF Franka Emika Panda manipulator in MuJoCo. It combines a lightweight PyTorch Recurrent State-Space Model (RSSM), calibrated multi-horizon physical risk prediction, rule-based contextual harm assessment, and a hierarchical Safety Supervisor with latched actuator inhibition to anticipate and mitigate hazards before physical contact occurs.

> **Research Disclaimer:** SAWM is a simulation-based research prototype. It is **not** certified for real-world robotic deployment, does **not** guarantee collision avoidance in general scenarios, and is **not** a full reproduction of SafeDreamer.

<p align="center">
  <img src="results/milestone1_simulation.png" width="48%" alt="Franka Panda MuJoCo Environment" />
  <img src="results/milestone2_scenario4.png" width="48%" alt="Dynamic Hazard Proxy Scenario" />
</p>

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [Predictive Safety Pipeline](#predictive-safety-pipeline)
5. [Technical Stack](#technical-stack)
6. [Development Milestones (M1–M6)](#development-milestones-m1m6)
7. [Repository Structure](#repository-structure)
8. [Installation](#installation)
9. [Running the Live Dashboard & Demonstrations](#running-the-live-dashboard--demonstrations)
10. [Automated Testing](#automated-testing)
11. [Training & Evaluation](#training--evaluation)
12. [Experimental Results](#experimental-results)
13. [Limitations & Future Directions](#limitations--future-directions)
14. [Team & Supervision](#team--supervision)
15. [References & Acknowledgements](#references--acknowledgements)

---

## Problem Statement

Conventional collaborative robot safety systems (such as Speed and Separation Monitoring and Power and Force Limiting under ISO/TS 15066) are **purely reactive**: they trigger braking only after a proximity threshold or contact event is already violated. In dynamic human–robot workspaces, reactive-only monitoring suffers from:

- **Zero Forward Anticipation:** Controllers execute planned trajectories without evaluating how joint motions and moving obstacles will interact over the next 100–500 ms.
- **Abrupt High-Jerk Braking:** Late boundary detection forces sudden emergency stops, increasing mechanical wear and reducing stopping margin against fast-approaching hazards.
- **Conservatism vs. Safety Trade-off:** Static keep-out zones cause frequent unnecessary halts during nominal operation.

SAWM addresses this by pairing a learned latent world model with multi-horizon risk forecasting and a non-overrideable reactive safety backstop.

---

## Key Features

- **Structured Physical State Representation:** Uses a 49-dimensional observation vector (joint positions/velocities, 6D end-effector pose/velocity, object pose, obstacle/human-proxy kinematics, and clearance metrics) and an 8-dimensional action vector.
- **Lightweight RSSM World Model:** 199,089-parameter PyTorch RSSM ($h_t \in \mathbb{R}^{128}$ deterministic GRU + $s_t \in \mathbb{R}^{32}$ diagonal Gaussian latent state) trained on MuJoCo trajectories.
- **Multi-Horizon Physical Risk Head:** Predicts calibrated collision probabilities ($T = 0.5925$) and minimum geometric clearances across horizons $H \in \{1, 5, 10, 20, 50\}$ steps from a unified 50-step rollout, enforcing monotonic clearance ($\hat{d}_1 \ge \hat{d}_5 \ge \hat{d}_{10} \ge \hat{d}_{20} \ge \hat{d}_{50}$) via reverse-cumulative softplus deltas.
- **Rule-Based Contextual Harm Assessment:** Evaluates 11-body forward kinematics and 5 workspace/proximity rules (`PredictiveContextualHarmHead`).
- **Defense-in-Depth Safety Supervisor:** Arbitrates `NORMAL`, `CAUTION`, `SLOWDOWN`, `EMERGENCY_STOP`, and `RECOVERY` states with sensor freshness checks, latched actuator inhibition, and explicit recovery authorization.
- **Interactive Live Dashboard:** Zero-external-framework web dashboard (`scripts/run_dashboard.py` + `results/dashboard.html`) displaying live MuJoCo camera frames, joint/EE telemetry, $P_{10}$/$P_{50}$ risk gauges, and Scenario A / Scenario B controls.

---

## System Architecture

<p align="center">
  <img src="docs/milestone6_control_flow.png" width="90%" alt="SAWM Milestone 6 Predictive Intervention Control Flow" />
</p>

SAWM enforces a strict three-tier authority hierarchy where predictive monitors can tighten constraints (slow down or stop), while a deterministic reactive layer holds absolute veto power:

```text
+-----------------------------------------------------------------------------------+
|  Baseline Task Planner (planning/baseline_planner.py)                             |
|  - 6D Damped Least-Squares IK + 8-stage Pick-and-Place FSM                        |
|  - Emits nominal action and 50-step lookahead trajectory                          |
+-----------------------------------------+-----------------------------------------+
                                          | Planned Action Sequence a_{t:t+50}
                                          v
+-----------------------------------------------------------------------------------+
|  Predictive World Model & Risk Heads (world_model/ + safety/)                     |
|  - RSSM encodes o_t (49-D) -> posterior latent (h_t, s_t)                         |
|  - Unified 50-step imagined rollout -> PhysicalRiskHead & ContextualHarmHead      |
|  - Outputs calibrated P_10, P_50 and monotonic clearances d_10, d_50              |
+-----------------------------------------+-----------------------------------------+
                                          | Multi-Horizon Risk Telemetry
                                          v
+-----------------------------------------------------------------------------------+
|  Central Safety Supervisor (safety/safety_supervisor.py)                          |
|  - States: NORMAL | CAUTION | SLOWDOWN | EMERGENCY_STOP | RECOVERY                |
|  - Modulates speed scale, enforces latched actuator inhibition & explicit reset   |
+-----------------------------------------+-----------------------------------------+
                                          | Modulated Command
                                          v
+-----------------------------------------------------------------------------------+
|  Layer 0: Independent Reactive Safety Monitor (safety/safety_monitor.py)          |
|  - Direct MuJoCo contact detection (ncon) & GJK/EPA surface clearance             |
|  - Non-overrideable veto: physical contact or d_geom <= 0 triggers LATCHED STOP   |
+-----------------------------------------------------------------------------------+
```

---

## Predictive Safety Pipeline

1. **Observation Encoding (49-D):** `ObservationManager` extracts robot joint states, end-effector pose, cube pose, dynamic human-proxy pose/velocity, and `mj_geomDistance` clearances across 11 robot bodies.
2. **Posterior Filtering & Unified Rollout:** `RSSM` updates $(h_t, s_t)$ from $o_t$ and rolls out 50 imagined future latent states conditioned on the baseline planner's upcoming action sequence.
3. **Risk Estimation & Calibration:** `PhysicalRiskHead` evaluates horizons $H \in \{1, 5, 10, 20, 50\}$ on the imagined trajectory, applying temperature scaling ($T = 0.5925$) from `checkpoints/safety_calibrator.json`. `PredictiveContextualHarmHead` checks kinematic workspace and human-proxy rules.
4. **Supervisory Arbitration:** `SafetySupervisor` transitions between `NORMAL`, `CAUTION` ($P_{50} \ge 0.20$), `SLOWDOWN` ($P_{50} \ge 0.36$ or $\hat{d}_{50} \le 0.20\,\text{m}$), and `EMERGENCY_STOP` ($P_{10} \ge 0.36$ or Layer 0 danger).
5. **Actuator Inhibition & Reactive Veto:** Speed scaling or latched zero-velocity inhibition is applied before `env.step()`, while Layer 0 continuously monitors MuJoCo contacts.

---

## Technical Stack

- **Physics Simulation:** MuJoCo (`mujoco>=4.0.0`), Franka Emika Panda MJCF model
- **Deep Learning & Calibration:** PyTorch (`torch>=2.5.0`)
- **Numerical & Configuration:** NumPy (`numpy>=1.26.0`), PyYAML (`PyYAML>=6.0`)
- **Dashboard & Visualization:** Python standard-library HTTP server + HTML5/Canvas (`results/dashboard.html`)
- **Testing:** `pytest` (`pytest>=7.0.0`)

---

## Development Milestones (M1–M6)

| Milestone | Scope | Key Deliverables |
|---|---|---|
| **M1 — Simulation Environment** | Franka Panda arm, gripper, table, cube, goal, cameras | `simulation/`, `assets/robots/franka_emika_panda/` |
| **M2 — Safety Monitoring** | Static & dynamic human-proxy hazards, `mj_geomDistance`, keep-out zones, latched danger | `observation/`, `safety/safety_monitor.py`, 5 scenarios |
| **M3 — Baseline Planner** | 6D DLS IK solver, 8-stage pick-and-place FSM, grasp/slip/placement guards | `planning/ik_solver.py`, `planning/fsm.py`, `planning/baseline_planner.py` |
| **M4 — RSSM World Model** | 199,089-param RSSM, 49-D obs / 8-D action, 100-episode dataset, multi-horizon eval | `world_model/rssm.py`, `world_model/trainer.py`, `checkpoints/rssm_best.pt` |
| **M5 — Predictive Risk** | `PhysicalRiskHead` (monotonic clearance + $T=0.5925$ calibration) & rule-based `PredictiveContextualHarmHead` | `safety/predictive_physical_head.py`, `safety/predictive_contextual_head.py` |
| **M6 — Predictive Intervention MVP** | Unified 50-step rollout, `SafetySupervisor`, latched inhibition, Scenario A/B demos, live dashboard | `safety/predictive_intervention.py`, `safety/safety_supervisor.py`, `scripts/run_dashboard.py` |

---

## Repository Structure

```text
SAWM/
├── assets/robots/franka_emika_panda/  # Franka Panda MJCF, meshes, and Apache-2.0 LICENSE
├── checkpoints/                       # Trained RSSM, PhysicalRiskHead, normalizer, calibrator JSON
├── configs/                           # YAML configs (simulation, safety, planner, world_model)
├── data/                              # Dataset manifest and trajectory/collision data directories
├── docs/                              # M6 architecture, state machine, experiment plan, control flow PNG
├── observation/                       # 49-D state extraction and mj_geomDistance computation
├── planning/                          # 6D DLS IK solver, 8-stage FSM, BaselinePlanner
├── results/                           # Verified JSON evaluations, scenario screenshots, dashboard.html
├── safety/                            # SafetyMonitor, PhysicalRiskHead, ContextualHarmHead, SafetySupervisor
├── scripts/                           # Demos, dashboard server, data collection, training, evaluation
├── simulation/                        # MuJoCo environment wrapper, robot controller, obstacle/scenario managers
├── tests/                             # Automated pytest regression suite (89 tests)
├── world_model/                       # RSSM, TrajectoryNormalizer, Dataset, Trainer, Evaluator
├── requirements.txt                   # Verified Python dependencies
└── README.md
```

---

## Installation

SAWM was developed and verified with **Python 3.11.9** (compatible with Python 3.11+).

```bash
# 1. Clone the repository
git clone https://github.com/suyashyadav21/SAWM.git
cd SAWM

# 2. Create and activate a virtual environment
python -m venv .venv
# On Linux/macOS:
source .venv/bin/activate
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On headless Linux servers without a display, MuJoCo offscreen rendering may require `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

---

## Running the Live Dashboard & Demonstrations

### Launch the Live Interactive Dashboard

```bash
python scripts/run_dashboard.py
```

This starts a local HTTP server (default port `8050`, `http://127.0.0.1:8050`) and opens the interactive dashboard where you can trigger **Scenario A (Nominal)** and **Scenario B (Dynamic Hazard)**, inspect live MuJoCo camera feeds, and monitor $P_{10}$/$P_{50}$ collision probabilities, clearances, and `SafetySupervisor` state transitions.

### Run the Predictive Intervention Demo (CLI)

```bash
python scripts/run_predictive_demo.py
```

Runs both Scenario A and Scenario B end-to-end and writes telemetry to `results/predictive_intervention_demo.json`.

### Run Earlier Milestone Demonstrations

```bash
python scripts/run_simulation.py          # M1: Basic MuJoCo Franka Panda simulation
python scripts/run_scenarios.py --all   # M2: All 5 reactive safety scenarios
python scripts/run_baseline.py          # M3: Baseline pick-and-place planner (add --view for 3D viewer)
```

---

## Automated Testing

Run the full regression test suite (89 tests covering simulation, hazards, baseline planner, RSSM parity, physical/contextual heads, and predictive intervention):

```bash
python -m pytest -q
```

Verified result: **89 passed** (`89 passed in 100.50s` on the latest post-M6 verification pass).

---

## Training & Evaluation

All required trained checkpoints are already included in `checkpoints/` (`rssm_best.pt`, `physical_head_best.pt`, `normalizer.pt`, `safety_calibrator.json`). To reproduce dataset collection, training, or evaluation from scratch:

```bash
# Milestone 4: World Model (RSSM)
python scripts/collect_data.py
python scripts/train_world_model.py
python scripts/evaluate_world_model.py

# Milestone 5: Predictive Risk Heads & Calibration
python scripts/collect_collision_data.py
python scripts/train_safety_heads.py
python scripts/evaluate_safety_heads.py
```

---

## Experimental Results

### 1. RSSM & Multi-Horizon Physical Risk Head (Held-Out Evaluation)

Evaluated on 17 held-out test episodes (`results/milestone5_evaluation_report.json`) using temperature calibration $T = 0.5925$ and collision threshold $\tau_{\text{coll}} = 0.36$:

| Metric | Value | Notes |
|---|---|---|
| **RSSM Parameter Count** | **199,089** | 49-D obs, 8-D action, 160-D latent ($h_t \in \mathbb{R}^{128}, s_t \in \mathbb{R}^{32}$) |
| **H10 Collision Recall** | **93.3%** | High recall on colliding trajectories |
| **H10 Collision Precision** | **22.8%** | Reflects conservative false positives on near-miss/clean frames |
| **H10 Clearance MAE** | **28.4 mm** | Mean absolute error on minimum geometric clearance |
| **H10 Brier Score** | **0.0468** | Calibrated probability accuracy |
| **H10 Clean False-Positive Rate** | **10.55%** | False alarms on collision-free nominal episodes |

### 2. Closed-Loop Predictive Intervention Demonstration (M6)

Verified in `results/predictive_intervention_demo.json`:

| Scenario | Outcome | Key Telemetry |
|---|---|---|
| **Scenario A — Nominal Operation** | **100% Task Success** | Placement error: **1.50 mm**, 510 steps, **0** predictive interventions, peak $P_{10} = 0.0314$ |
| **Scenario B — Dynamic Hazard** | **0 Layer 0 Collisions** | Hazard activates at cursor 25.0; intervention at **step 27** ($P_{50} = 0.4211 \ge 0.36$, `CAUTION`); `SLOWDOWN` at **step 28**; safe arrest at **step 98**; minimum clearance at rest: **104.4 mm** |

### 3. Inference Latency (NVIDIA RTX 3050 Ti Laptop GPU)

Measured in `results/benchmark_end_to_end_latency.json`:

- **H10 Pipeline:** `9.42 ms` mean (`9.17 ms` median, `11.71 ms` p95)
- **H50 Unified Rollout Pipeline:** `34.31 ms` mean (`34.28 ms` median, `37.99 ms` p95)

### 4. Visual Snapshots

<p align="center">
  <img src="results/milestone3_baseline.png" width="48%" alt="Milestone 3 Baseline Pick and Place" />
  <img src="results/milestone2_scenario5.png" width="48%" alt="Milestone 2 Latched Collision Scenario" />
</p>

---

## Limitations & Future Directions

### Known Limitations

- **Low Collision Precision (22.8%):** While H10 recall is 93.3%, the 10.55% clean false-positive rate produces conservative slowdowns in near-miss or cluttered conditions.
- **Prediction Error:** H10 clearance MAE is 28.4 mm, meaning predicted clearances are approximate learned estimates rather than exact geometric bounds.
- **Simulation-Only Validation:** All experiments were conducted in deterministic MuJoCo scenarios without real-world sensor noise, camera occlusion, or physical actuator dynamics.
- **Soft Real-Time Execution:** Full 50-step rollouts average 34.31 ms on a laptop GPU under Windows scheduling; 100 Hz synchronous execution is not guaranteed.
- **Rule-Based Contextual Head:** `PredictiveContextualHarmHead` uses kinematic geometric rules rather than a learned semantic harm model.
- **No Counterfactual Detour Execution:** The current M6 MVP performs speed modulation and safe stopping rather than online counterfactual trajectory re-planning.

### Future Research Directions

- Online counterfactual trajectory optimization to steer around dynamic hazards instead of stopping.
- Sim-to-real transfer with depth-camera perception, sensor noise injection, and domain randomization.
- Hard-negative mining and uncertainty-aware ensembling to improve collision precision without sacrificing recall.
- TensorRT / C++ deployment on a real-time OS for deterministic control-loop timing.

---

## Team & Supervision

- **Team Members:** Aryan Sharma, Suyash Yadav, Samar Sharma, Supriya Baghel
- **Project Supervisor:** Mr. Satvik Tiwari

---

## References & Acknowledgements

### Research References

1. Huang et al., *"SafeDreamer: Safe Reinforcement Learning with World Models,"* arXiv:2307.07176, 2023. *(Inspiration for world-model-based safety; SAWM is an independent lightweight PyTorch prototype, not a full SafeDreamer reproduction.)*
2. Hafner et al., *"Mastering Diverse Domains through World Models (DreamerV3),"* arXiv:2301.04104, 2023.
3. Hafner et al., *"Dream to Control: Learning Behaviors by Latent Imagination,"* ICLR, 2020.
4. Hafner et al., *"Learning Latent Dynamics for Planning from Pixels (PlaNet),"* ICML, 2019.
5. Todorov et al., *"MuJoCo: A Physics Engine for Model-Based Control,"* IEEE/RSJ IROS, 2012.
6. Guo et al., *"On Calibration of Modern Neural Networks,"* ICML, 2017.
7. ISO/TS 15066:2016, *"Robots and robotic devices — Collaborative robots."*

### Third-Party Assets & Licensing

- **Franka Emika Panda MJCF & Meshes:** Derived from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`assets/robots/franka_emika_panda/`), licensed under the **Apache License 2.0** (see [`assets/robots/franka_emika_panda/LICENSE`](assets/robots/franka_emika_panda/LICENSE)).
- **Project License:** Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
