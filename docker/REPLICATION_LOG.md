---
venue: IROS
year: 2025
repo: AdrianPrados__GaussianBeliefPropagationDualArm
url: https://github.com/AdrianPrados/GaussianBeliefPropagationDualArm
commit: 25936d8
paper: Coordination of Learned Decoupled Dual-Arm Tasks through Gaussian Belief Propagation
languages: Python (GBP/PyBullet demos); vendored C++ ROS 1 packages unused
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/run_headless.py
base_image: python:3.10-slim
gpu_required: "no"
data: bundled (pybullet_data KUKA IIWA URDF; Bezier reference paths defined in the scripts)
demo: runs upstream test_factorgraph.py, test_motion2D.py, test_motion3D.py and 2armsBullet.py (PyBullet DIRECT) unchanged via runpy with headless monkeypatches and stop conditions; reports GBP timing, goal reaching, clearances and arm-arm contacts
run_command: docker build --progress=plain -t osrr/adrianprados__gaussianbeliefpropagationdualarm:demo . && docker run --rm --name osrr_gbpdual osrr/adrianprados__gaussianbeliefpropagationdualarm:demo
result: success
result_detail: "factor graph test matches analytic beliefs; 2D/3D agents reach goal (frames 198/30) without obstacle penetration (min clearance 24.8 px / 2.4); dual IIWA: both arms complete (cycles 61/72 of 75), min EE-EE 23.9 cm (reference paths would come within 5.3 cm), min link-link 9.7 cm, 0 contacts; GBP 12-iteration step 0.8 s (~67 ms/iter) on CPU"
fixes: scripts are GUI-only infinite loops -> runpy wrapper with p.GUI->p.DIRECT, time.sleep no-op, SDL dummy, matplotlib Agg, Env.step_plan/step_move wrapped for timing/metrics and StopDemo exception; pybullet 3.2.6 compiled from sdist (build-essential)
image_size: 1.28 GB
build_minutes: 4
work_minutes: 35
date: "2026-12-06"
---

## Summary
Pure-Python Gaussian Belief Propagation (GBP) motion coordination of two end-effector "agents".
All four requested scripts were run headless in Docker on CPU, unmodified, through a
runpy-based wrapper that removes the GUI, stops the endless loops on task completion and collects
metrics. Everything passed: the factor-graph test matches the analytic solution, the single-agent
2D/3D examples reach their goal around the obstacle, and in the dual-KUKA PyBullet scenario
both arms finish their crossing paths with no arm-arm contact.

## Repository
- `factor_graphs/` (Gaussian in information form, VNode/FNode, loopy propagation), `motionGBP/`
  (2D/3D agents; dynamics, obstacle and inter-agent distance factors; `Env.step_plan(iters=12)`).
- `test_factorgraph.py`, `test_motion2D.py` (pygame), `test_motion3D.py` (matplotlib),
  `2armsBullet.py` (2x IIWA, PyBullet GUI), `AdamGBP.py` (ADAM 2x UR3 beta simulator,
  hard-coded `/home/adrian/...` CSV paths; not part of the requested run).
- The LfD (TP-GMM) part is not in this repo (separate repository). The arm demo uses
  quadratic Bezier reference paths that stand in for learned paths. Nothing is trained.
- No Dockerfile, no requirements file. README asks for conda Python 3.10.16 (`itertools.pairwise`).

## Steps
1. Read the README and scripts. Every script is an interactive `while True` loop with a GUI
   (pygame, plt.pause, `p.connect(p.GUI)`) and never terminates. `2armsBullet.py` only exits
   its loop on KeyboardInterrupt and then keeps looping after plotting.
2. Dockerfile: python:3.10-slim with numpy 1.26.4, scipy 1.13.1, pandas 2.2.3, matplotlib 3.9.4,
   pygame 2.6.1 and pybullet 3.2.6. pybullet built from sdist, about 2.5 min.
   First build: about 4 min. Image: 1.28 GB.
3. `docker/run_headless.py`: runs each upstream script with `runpy.run_path(..., "__main__")`.
   It patches `p.connect` (GUI->DIRECT), `time.sleep`, `plt.pause`/`plt.show`, `pg.time.delay`,
   `p.loadURDF` (to get the KUKA ids) and `p.stepSimulation` (cap on simulation steps).
   It wraps `Env.add_agent`, `Env.step_plan` (timing) and `Env.step_move` (metrics and stop
   condition). The stop condition raises `StopDemo`, which the scripts' `except KeyboardInterrupt`
   does not catch. Upstream stdout (very verbose debug prints) goes to `/tmp/gbp_logs/<part>.stdout.log`.
4. First run problems, both in my wrapper: (a) the factor-graph check expected exact values, but
   the beliefs are about 1e-4 off because VNode beliefs start from `Gaussian.identity`, a weak
   prior. Fixed by comparing with atol=1e-3. (b) The goal-distance helper assumed 3D; fixed for the
   2D agent. After that all parts passed.
5. Checked the dual-arm log. The explicit agent-agent branch of `Agent3D.step_move` ("Esquiva
   esquiva") never runs, because it is gated by `find_near(range=0)`, so `d < 0` is never true.
   Arm-arm avoidance therefore comes from (i) inter-agent `DistFNode`s in GBP (`step_connect`
   uses range 1000) and (ii) the other arm's link spheres in each agent's obstacle map. Mode counts
   in the log: 75 follow-path, 42 obstacle-avoid, 31 recovery.

## Result
```
=================== factorgraph ===================
[factorgraph] 2D beliefs match analytic {'v0': [1.5, 1.], 'v1': [3., 3.]}: True; 3D beliefs match analytic {'v0': [1.5, 1., 2.], 'v1': [3., 2., 1.]}: True (atol 1e-3)
[factorgraph] RESULT: PASS
=================== motion2d ===================
[motion2d] frames=203 wall=23.8s err=None
[motion2d] GBP step_plan (12 iters): n=203 mean=114.9 ms median=120.8 ms max=164.6 ms (-> 9.58 ms per GBP iteration)
[motion2d] min clearance agent-surface to obstacle-surface = 24.76 px (negative = penetration); final dist to goal = 0.04; reached goal at frame 198
[motion2d] RESULT: PASS
=================== motion3d ===================
[motion3d] frames=33 wall=9.9s err=None
[motion3d] GBP step_plan (12 iters): n=33 mean=251.5 ms median=231.3 ms max=505.0 ms (-> 20.96 ms per GBP iteration)
[motion3d] min clearance agent-sphere to obstacle-sphere = 2.39 (negative = penetration); final dist to goal = 0.04; reached goal at frame 30
[motion3d] RESULT: PASS
=================== arms ===================
[arms] PyBullet DIRECT, 2x KUKA IIWA; GBP move cycles=75 sim steps=325 wall=61.5s err=None
[arms] GBP step_plan (12 iters): n=75 mean=798.0 ms median=778.0 ms max=1709.4 ms (-> 66.50 ms per GBP iteration)
[arms] task completion (GBP state within 10 cm of path end, path index at end): {'a0': 'cycle 61', 'a1': 'cycle 72'}; final dist to goal [cm]: {'a0': 0.0, 'a1': 0.0}
[arms] min EE-EE distance = 23.9 cm; min GBP agent-agent distance = 23.9 cm (DistFNode safe_dist = 20 cm)
[arms] min arm-arm link distance (pybullet getClosestPoints) = 9.7 cm; arm-arm contact samples = 0
[arms] min EE clearance to fixed obstacle sphere = 14.8 cm
[arms] EE deviation from reference (LfD-style) path [cm] mean/max: {'a0': (3.4, 12.8), 'a1': (5.8, 18.5)}
[arms] RESULT: PASS
[demo] RESULT: PASS
```
- Reference: if both arms simply followed their reference paths in step (no GBP), the paths
  would come within 5.3 cm at index 51, and at 0.26 cm when not time-synchronized. With GBP the
  end-effectors never got closer than 23.9 cm, above the 20 cm `DistFNode` safe distance. Each
  reference path passes 3.3/4.5 cm from the surface of the fixed obstacle; the executed
  end-effectors stayed at least 14.8 cm from it.
- Results are deterministic with `DEMO_SEED=0`: two runs gave identical metrics. Timing varies
  with CPU load.
- Comparison with the paper: I could not get the paper's quantitative tables (IEEE paywall,
  no arXiv version found), so iteration times cannot be compared number for number.
  Qualitatively the claims hold: smooth, collision-free coordination of independently defined
  paths without replanning, and GBP converges within a fixed 12 iterations per control step.
  The arm-demo step costs about 0.8 s on CPU because the implementation is pure-Python numpy
  with many small 6x6/12x12 inversions; the paper's real-time claims probably depend on
  hardware and implementation.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/AdrianPrados__GaussianBeliefPropagationDualArm.git
cd AdrianPrados__GaussianBeliefPropagationDualArm
docker build --progress=plain -t osrr/adrianprados__gaussianbeliefpropagationdualarm:demo .
docker run --rm --name osrr_gbpdual osrr/adrianprados__gaussianbeliefpropagationdualarm:demo
# single part:  ... :demo python docker/run_headless.py arms   (factorgraph|motion2d|motion3d|arms)
# env: DEMO_PARTS, DEMO_MAX_ITERS (400), DEMO_2D_FRAMES (300), DEMO_3D_FRAMES (150), DEMO_SEED (0), DEMO_TIMEOUT
```
About 1.5 min of run time on 3 CPUs.

## Limitations / notes
- The LfD/TP-GMM module is not in the repo. The "learned" paths in the examples are analytic Bezier curves.
- Upstream `test_motion2D.py`/`test_motion3D.py` add only one agent (the second is commented
  out), so they test obstacle avoidance and path following, not multi-agent avoidance.
  Multi-agent coordination is only exercised in `2armsBullet.py`.
- Task completion means the GBP agent state reached the end of the reference path (within 10 cm,
  in practice 0.0 cm) and the path index reached the end. The IK pursuit loop then brings the real
  EE to within 5 cm of each GBP state. End-effector orientation is fixed.
- `AdamGBP.py` (ADAM robot, bundled LfD CSVs) was not run. It has hard-coded absolute data paths
  and a beta simulator, and it was outside the requested scope.
- Arm-arm collision was checked with PyBullet `getClosestPoints` between the two KUKA models,
  sampled once per GBP cycle.
- The vendored ROS 1 packages under `Adam_sim/paquetes_simulacion` are not built or used.
- CPU-only (the host GPU is down), runs capped at 3 CPUs. No GPU path is needed.
