#!/usr/bin/env python3
"""Headless runner for the upstream GBP dual-arm scripts (replication helper, not upstream).

The upstream scripts are executed UNCHANGED with runpy; only library entry points are
monkeypatched so they run headless and terminate:
  * pybullet.connect(p.GUI) -> p.DIRECT, time.sleep -> no-op
  * pygame uses SDL dummy video driver; matplotlib uses Agg, plt.pause/plt.show -> no-op
  * Env.step_plan / Env.step_move (motionGBP) are wrapped to time GBP and to collect metrics;
    a StopDemo exception (not caught by the scripts' `except KeyboardInterrupt`) ends the
    otherwise endless `while True` loops once the task is complete or a frame cap is reached.
The (very verbose) prints of the upstream code go to /tmp/gbp_logs/<part>.stdout.log.

Usage: python docker/run_headless.py factorgraph|motion2d|motion3d|arms|adam
Each part prints `[part] RESULT: PASS|FAIL ...` and exits 0/1.
"""
import contextlib
import io
import os
import runpy
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
LOGDIR = os.environ.get("DEMO_LOG_DIR", "/tmp/gbp_logs")
os.makedirs(LOGDIR, exist_ok=True)
SEED = int(os.environ.get("DEMO_SEED", "0"))


class StopDemo(Exception):
    pass


_real_sleep = time.sleep


def _quiet_run(part, path):
    """Run an upstream script as __main__, redirecting its stdout to a log file."""
    np.random.seed(SEED)
    logf = open(os.path.join(LOGDIR, f"{part}.stdout.log"), "w")
    t0 = time.perf_counter()
    err = None
    with contextlib.redirect_stdout(logf):
        try:
            runpy.run_path(path, run_name="__main__")
        except StopDemo:
            pass
        except SystemExit as e:  # pygame quit etc.
            err = f"SystemExit({e.code})"
    logf.close()
    return time.perf_counter() - t0, err


def _wrap_env(EnvCls, on_move):
    """Time Env.step_plan (one GBP planning step = 12 message-passing iterations) and
    call on_move(env, n) after every Env.step_move."""
    stats = {"plan_s": [], "moves": 0}
    orig_plan, orig_move = EnvCls.step_plan, EnvCls.step_move

    def step_plan(self, iters=12):
        t = time.perf_counter()
        orig_plan(self, iters)
        stats["plan_s"].append(time.perf_counter() - t)

    def step_move(self):
        orig_move(self)
        stats["moves"] += 1
        on_move(self, stats["moves"])

    EnvCls.step_plan, EnvCls.step_move = step_plan, step_move
    return stats


def _timing_str(stats):
    a = np.array(stats["plan_s"]) * 1000
    if a.size == 0:
        return "no GBP steps"
    return (f"GBP step_plan (12 iters): n={a.size} mean={a.mean():.1f} ms "
            f"median={np.median(a):.1f} ms max={a.max():.1f} ms "
            f"(-> {a.mean()/12:.2f} ms per GBP iteration)")


def _completion(agent, tol):
    goal = np.asarray(agent.path[-1][:3], float)
    pos = np.asarray(agent.get_state()[0][:goal.size], float)
    d = float(np.linalg.norm(pos - goal))
    return agent._current_index >= len(agent.path) - 1 and d < tol, d


# --------------------------------------------------------------------------------------------
def part_factorgraph():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        g = runpy.run_path("test_factorgraph.py", run_name="__main__")
    out = buf.getvalue()
    print(out.rstrip())
    # Tree-structured graph -> GBP is exact. v0: prior N(1,I) x marginal of f01 N(2/1/3,I)
    # -> mean of v0 = average; v1 = marginal of f01 (v0 does not shift v1: diagonal cov).
    beliefs = g["beliefs"]
    got = {v.name: p.mean[:, 0] for v, p in beliefs.items()}
    exp3 = {"v0": np.array([1.5, 1.0, 2.0]), "v1": np.array([3.0, 2.0, 1.0])}
    # (VNode beliefs start from Gaussian.identity, a weak prior, hence ~1e-4 deviations)
    ok = all(np.allclose(got[k], exp3[k], atol=1e-3) for k in exp3)
    g2 = {}
    for line in out.split("Example in 3D")[0].replace("[", " ").replace("]", " ").split("v")[1:]:
        tok = line.split()
        if tok and tok[0] in ("0", "1"):
            g2["v" + tok[0]] = np.array([float(t) for t in tok[1:3]])
    exp2 = {"v0": np.array([1.5, 1.0]), "v1": np.array([3.0, 3.0])}
    ok2 = all(k in g2 and np.allclose(g2[k], exp2[k], atol=1e-3) for k in exp2)
    res = "PASS" if (ok and ok2) else "FAIL"
    print(f"[factorgraph] 2D beliefs match analytic {exp2}: {ok2}; 3D beliefs match analytic {exp3}: {ok} (atol 1e-3)")
    print(f"[factorgraph] RESULT: {res}")
    return res == "PASS"


def part_motion2d():
    import pygame as pg
    from motionGBP import agent as ag

    nmax = int(os.environ.get("DEMO_2D_FRAMES", "300"))
    agents = []
    orig_add = ag.Env.add_agent
    ag.Env.add_agent = lambda self, a: (agents.append(a), orig_add(self, a))[1]
    m = {"clear": np.inf, "done_at": None, "dgoal": None}

    def on_move(env, n):
        a = agents[0]
        x, y = a.get_state()[0][:2]
        for o in a._omap.objects.values():
            c = np.hypot(x - o["centerx"], y - o["centery"]) - o["radius"] - a._radius
            m["clear"] = min(m["clear"], c)
        done, d = _completion(a, 10)
        m["dgoal"] = d
        if done and m["done_at"] is None:
            m["done_at"] = n
        if n >= nmax or (m["done_at"] and n >= m["done_at"] + 5):
            raise StopDemo

    stats = _wrap_env(ag.Env, on_move)
    pg.time.delay = lambda *_: None
    wall, err = _quiet_run("motion2d", "test_motion2D.py")
    print(f"[motion2d] frames={stats['moves']} wall={wall:.1f}s err={err}")
    print(f"[motion2d] {_timing_str(stats)}")
    print(f"[motion2d] min clearance agent-surface to obstacle-surface = {m['clear']:.2f} px "
          f"(negative = penetration); final dist to goal = {m['dgoal']:.2f}; reached goal at frame {m['done_at']}")
    # success = reached goal; obstacle clearance is reported separately
    res = "PASS" if m["done_at"] is not None else "FAIL"
    print(f"[motion2d] RESULT: {res}")
    return res == "PASS"


def part_motion3d():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from motionGBP import agent3D as ag

    nmax = int(os.environ.get("DEMO_3D_FRAMES", "150"))
    agents = []
    orig_add = ag.Env.add_agent
    ag.Env.add_agent = lambda self, a: (agents.append(a), orig_add(self, a))[1]
    m = {"clear": np.inf, "done_at": None, "dgoal": None}

    def on_move(env, n):
        a = agents[0]
        x, y, z = a.get_state()[0][:3]
        for o in a._omap.objects.values():
            c = np.linalg.norm([x - o["centerx"], y - o["centery"], z - o["centerz"]]) - o["radius"] - a._radius
            m["clear"] = min(m["clear"], c)
        done, d = _completion(a, 5)
        m["dgoal"] = d
        if done and m["done_at"] is None:
            m["done_at"] = n
        if n >= nmax or (m["done_at"] and n >= m["done_at"] + 3):
            raise StopDemo

    stats = _wrap_env(ag.Env, on_move)
    plt.pause = lambda *_: None
    plt.show = lambda *a, **k: None
    wall, err = _quiet_run("motion3d", "test_motion3D.py")
    print(f"[motion3d] frames={stats['moves']} wall={wall:.1f}s err={err}")
    print(f"[motion3d] {_timing_str(stats)}")
    print(f"[motion3d] min clearance agent-sphere to obstacle-sphere = {m['clear']:.2f} "
          f"(negative = penetration); final dist to goal = {m['dgoal']:.2f}; reached goal at frame {m['done_at']}")
    res = "PASS" if m["done_at"] is not None else "FAIL"
    print(f"[motion3d] RESULT: {res}")
    return res == "PASS"


def part_arms():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pybullet as p
    from motionGBP import agent3D as ag

    nmax = int(os.environ.get("DEMO_MAX_ITERS", "400"))
    maxsteps = int(os.environ.get("DEMO_MAX_SIMSTEPS", "200000"))
    plt.show = lambda *a, **k: None
    time.sleep = lambda *_: None

    orig_connect = p.connect
    p.connect = lambda mode, *a, **k: orig_connect(p.DIRECT if mode == p.GUI else mode, *a, **k)
    kukas = []
    orig_load = p.loadURDF

    def loadURDF(f, *a, **k):
        i = orig_load(f, *a, **k)
        if "kuka" in f:
            kukas.append(i)
        return i
    p.loadURDF = loadURDF
    nsim = [0]
    orig_step = p.stepSimulation

    def stepSimulation(*a, **k):
        nsim[0] += 1
        if nsim[0] > maxsteps:
            raise StopDemo("sim-step cap (IK pursuit loop not converging)")
        return orig_step(*a, **k)
    p.stepSimulation = stepSimulation

    agents = []
    orig_add = ag.Env.add_agent
    ag.Env.add_agent = lambda self, a: (agents.append(a), orig_add(self, a))[1]
    m = {"ee_min": np.inf, "agent_min": np.inf, "link_min": np.inf, "contacts": 0,
         "obs_min": np.inf, "done": {}, "dgoal": {}, "both_at": None, "lfd_dev": {}}
    obs_c, obs_r = np.array([0.10, 0.25, 0.50]), 0.05  # fixed obstacle of 2armsBullet.py
    ee_hist = {0: [], 1: []}

    def on_move(env, n):
        k1, k2 = kukas
        e1 = np.array(p.getLinkState(k1, 6)[4])
        e2 = np.array(p.getLinkState(k2, 6)[4])
        ee_hist[0].append(e1)
        ee_hist[1].append(e2)
        m["ee_min"] = min(m["ee_min"], float(np.linalg.norm(e1 - e2)))
        s0 = np.array(agents[0].get_state()[0][:3])
        s1 = np.array(agents[1].get_state()[0][:3])
        m["agent_min"] = min(m["agent_min"], float(np.linalg.norm(s0 - s1)) / 100)
        cps = p.getClosestPoints(k1, k2, distance=1.0)
        if cps:
            m["link_min"] = min(m["link_min"], min(c[8] for c in cps))
        m["contacts"] += len([c for c in cps if c[8] <= 0.0])
        m["obs_min"] = min(m["obs_min"], float(np.linalg.norm(e1 - obs_c)) - obs_r,
                           float(np.linalg.norm(e2 - obs_c)) - obs_r)
        for a in agents:
            done, d = _completion(a, 10)
            m["dgoal"][a.name] = d
            if done and a.name not in m["done"]:
                m["done"][a.name] = n
        if len(m["done"]) == 2 and m["both_at"] is None:
            m["both_at"] = n
        if n >= nmax or (m["both_at"] and n >= m["both_at"] + 3):
            raise StopDemo

    stats = _wrap_env(ag.Env, on_move)
    wall, err = _quiet_run("arms", "2armsBullet.py")
    for i, a in enumerate(agents):
        path = np.array(a.path)[:, :3] / 100
        ee = np.array(ee_hist[i])
        dev = [np.min(np.linalg.norm(path - e, axis=1)) for e in ee]
        m["lfd_dev"][a.name] = (float(np.mean(dev)), float(np.max(dev)))
    print(f"[arms] PyBullet DIRECT, 2x KUKA IIWA; GBP move cycles={stats['moves']} "
          f"sim steps={nsim[0]} wall={wall:.1f}s err={err}")
    print(f"[arms] {_timing_str(stats)}")
    print(f"[arms] task completion (GBP state within 10 cm of path end, path index at end): "
          f"{ {k: f'cycle {v}' for k, v in m['done'].items()} }; final dist to goal [cm]: "
          f"{ {k: round(v, 1) for k, v in m['dgoal'].items()} }")
    print(f"[arms] min EE-EE distance = {m['ee_min']*100:.1f} cm; min GBP agent-agent distance = "
          f"{m['agent_min']*100:.1f} cm (DistFNode safe_dist = 20 cm)")
    print(f"[arms] min arm-arm link distance (pybullet getClosestPoints) = {m['link_min']*100:.1f} cm; "
          f"arm-arm contact samples = {m['contacts']}")
    print(f"[arms] min EE clearance to fixed obstacle sphere = {m['obs_min']*100:.1f} cm")
    print(f"[arms] EE deviation from reference (LfD-style) path [cm] mean/max: "
          f"{ {k: (round(v[0]*100, 1), round(v[1]*100, 1)) for k, v in m['lfd_dev'].items()} }")
    ok = len(m["done"]) == 2 and m["contacts"] == 0
    res = "PASS" if ok else "FAIL"
    print(f"[arms] RESULT: {res}")
    return ok


PARTS = {"factorgraph": part_factorgraph, "motion2d": part_motion2d,
         "motion3d": part_motion3d, "arms": part_arms}

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "factorgraph"
    sys.exit(0 if PARTS[part]() else 1)
