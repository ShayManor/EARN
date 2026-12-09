#!/usr/bin/env bash
# One command for the oval suite on the Jetson.
#   spot-o         start or resume, then show progress. If already running, just show progress.
#   spot-o stop    finish the current lap, then sit and release.
#   Ctrl-C only stops watching. The run keeps going until `spot-o stop`, or the E-stop.
#   Extra arguments go to the suite, for example: spot-o --seeds 42 142
set -eo pipefail
REPO=/mnt/data/RL-Sim2Real
LOG="${SPOT_O_LOG:-/mnt/data/suite.log}"
TRACK="${SPOT_O_TRACK:-/mnt/data/spot_oval}"
if [ "${1:-}" = "stop" ]; then
    exec "$REPO/scripts/spot_suite_jetson.sh" stop
fi
wait_for_link() {
    echo "Waiting for 20 s of steady ping to Spot before starting. Ctrl-C to cancel."
    local good=0 rtt
    while [ "$good" -lt 40 ]; do
        if rtt=$(ping -c 1 -W 1 "${SPOT_IP:-192.168.50.3}" | sed -n 's/.*time=\([0-9]*\).*/\1/p') && [ -n "$rtt" ] && [ "$rtt" -lt 100 ]; then
            good=$((good + 1))
        else
            if [ "$good" -gt 0 ]; then echo "Link gap after $((good / 2)) s, starting the count again."; fi
            good=0
        fi
        sleep 0.5
    done
}
if sudo docker ps --format '{{.Names}}' | grep -qx spot-suite; then
    echo "Already running. Showing progress. Ctrl-C only stops watching."
else
    case " $* " in *" --sim "*) ;; *) wait_for_link ;; esac
    echo "Starting in 3 s. Spot will move. E-stop in hand. Ctrl-C now to cancel."
    sleep 3
    setsid nohup "$REPO/scripts/spot_suite_jetson.sh" --core-only --auto-go --laps 75 \
        --only sweep_v070 sweep_v100 ours_seed dial_a050 dial_a100 dflf_seed cheq_seed ilc_seed ibrl_seed \
        --spline-path "$TRACK/figure8_spline.json" --frame-path "$TRACK/run_frame.json" "$@" \
        > "$LOG" 2>&1 < /dev/null &
    sleep 2
    echo "Running. Ctrl-C only stops watching. Run spot-o to watch again, spot-o stop to stop."
fi
exec tail -n 5 -f "$LOG"
