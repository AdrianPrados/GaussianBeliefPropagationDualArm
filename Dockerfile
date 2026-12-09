# Headless replication image for "Coordination of Learned Decoupled Dual-Arm Tasks through
# Gaussian Belief Propagation" (Prados et al., IROS 2025).
#
# Pure-Python (numpy) GBP factor graphs + PyBullet. CPU only, no GPU needed.
#
# Build:
#   docker build --progress=plain -t osrr/adrianprados__gaussianbeliefpropagationdualarm:demo .
# Run the full headless demo (unit test + 2D/3D GBP examples + dual-IIWA PyBullet demo):
#   docker run --rm --name osrr_gbpdual osrr/adrianprados__gaussianbeliefpropagationdualarm:demo
# Run a single part:
#   docker run --rm osrr/adrianprados__gaussianbeliefpropagationdualarm:demo python docker/run_headless.py factorgraph|motion2d|motion3d|arms|adam
# Env vars: DEMO_MAX_ITERS (max GBP plan/move cycles of the arm demo, default 400),
#           DEMO_2D_FRAMES / DEMO_3D_FRAMES (frames for test_motion2D/3D, default 300/150),
#           DEMO_SEED (numpy seed, default 0).
# The upstream scripts are run unchanged (runpy) with monkeypatches: p.GUI -> p.DIRECT,
# time.sleep -> no-op, pygame dummy video driver, matplotlib Agg; frame/iteration counters stop
# the otherwise endless while-True loops and collect metrics. Prints "[demo] RESULT: PASS|FAIL".
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg SDL_VIDEODRIVER=dummy \
    SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 matplotlib==3.9.4 \
    pygame==2.6.1 pybullet==3.2.6

WORKDIR /workspace/GBPDualArm
COPY . .
CMD ["bash", "docker/run_demo.sh"]
