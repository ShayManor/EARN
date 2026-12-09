#!/usr/bin/env bash
# Run the resumable Spot suite on the Jetson in spot-jax:latest. Re-run the same command to resume.
#   spot_suite_jetson.sh                 real robot, default output and the saved spline and frame
#   spot_suite_jetson.sh --sim --laps 4  dry run with no robot
#   spot_suite_jetson.sh stop            finish the current lap, then sit and release
set -eo pipefail
DATA_DIR=/mnt/data
REPO_DIR=/mnt/data/RL-Sim2Real
OUT_DIR="${SPOT_SUITE_OUT:-$DATA_DIR/spot_suite}"
RESULTS="$DATA_DIR/spot_figure8_results"
if [ "${1:-}" = "stop" ]; then
    sudo touch "$OUT_DIR/STOP" && echo "Stopping after the current lap."
    exit 0
fi
if sudo docker ps --format '{{.Names}}' | grep -qx spot-suite; then
    echo "A suite is already running. Watch it with: tail -f /mnt/data/suite.log" >&2
    echo "Stop it first with: $0 stop" >&2
    exit 1
fi
TTY_FLAGS="-i"; [ -t 0 ] && TTY_FLAGS="-it"
mkdir -p "$DATA_DIR/spot_figure8_logs"
sudo mkdir -p "$OUT_DIR"
LOG="$DATA_DIR/spot_figure8_logs/suite_$(date +%Y%m%d_%H%M%S).log"
ARGS=$(printf '%q ' "$@")
sudo bash -c "
    set -eo pipefail
    source '$DATA_DIR/spot.env'
    export SPOT_IP=\"\${SPOT_IP:-192.168.50.3}\"
    export SPOT_USERNAME=\"\${SPOT_USERNAME:-user}\"
    docker rm -f spot-suite >/dev/null 2>&1 || true
    docker run --rm $TTY_FLAGS --name spot-suite --network host \
        -e SPOT_IP=\"\$SPOT_IP\" -e SPOT_USERNAME=\"\$SPOT_USERNAME\" -e SPOT_PASSWORD=\"\${SPOT_PASSWORD:-}\" \
        -e PYTHONPATH=/workspace/src -e PYTHONUNBUFFERED=1 \
        -v '$DATA_DIR:/mnt/data' -v '$REPO_DIR:/workspace' -w /workspace spot-jax:latest \
        python3 scripts/run_spot_suite.py --out '$OUT_DIR' \
        --spline-path '$RESULTS/figure8_spline.json' --frame-path '$RESULTS/run_frame.json' $ARGS
" 2>&1 | tee "$LOG"
