#!/usr/bin/env bash
# Headless demo of GaussianBeliefPropagationDualArm (replication helper).
# Runs test_factorgraph.py, test_motion2D.py, test_motion3D.py and 2armsBullet.py (PyBullet
# DIRECT mode) through docker/run_headless.py and prints "[demo] RESULT: PASS|FAIL".
# Env: DEMO_PARTS (default "factorgraph motion2d motion3d arms"), DEMO_TIMEOUT per part [s, 1800].
set -u
cd "$(dirname "$(readlink -f "$0")")/.."
PARTS="${DEMO_PARTS:-factorgraph motion2d motion3d arms}"
TIMEOUT="${DEMO_TIMEOUT:-1800}"
fail=0
for part in ${PARTS}; do
    echo "=================== ${part} ==================="
    if ! timeout "${TIMEOUT}" python docker/run_headless.py "${part}"; then
        echo "[${part}] FAILED (exit $?)"
        fail=1
    fi
done
echo "Upstream script stdout logs: ${DEMO_LOG_DIR:-/tmp/gbp_logs}/"
if [[ ${fail} == 0 ]]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit ${fail}
