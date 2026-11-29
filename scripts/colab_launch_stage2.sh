#!/usr/bin/env bash
# Start the Track B Stage 2 runner detached on a Colab VM, so it survives the ssh call and the agent.
#
# Run locally:  scripts/colab_launch_stage2.sh <session> [run_track_b_stage2 args...]
# e.g.          scripts/colab_launch_stage2.sh tb11 --rerun eval_A14 eval_A14b
# The Track B Drive sync and CheXpert cache flags are always passed. Output goes to
# /content/stage2.log and the PID to /content/stage2.pid; watch it with scripts/colab_watch.sh.
#
# Launches through `colab ssh` with setsid + nohup: `colab exec` of a Popen script drops its
# connection before the child starts.
set -euo pipefail

session="${1:?usage: colab_launch_stage2.sh <session> [run_track_b_stage2 args...]}"
shift
args="$*"
drive="/content/drive/MyDrive/xray_outputs_track_b"
cache="/content/drive/MyDrive/chexpert_track_b"

timeout 90 colab ssh -s "$session" -- "cd /content/xray && setsid nohup python -m scripts.run_track_b_stage2 \
  $args --drive-sync-dir $drive --chexpert-cache-dir $cache > /content/stage2.log 2>&1 < /dev/null & \
  echo \$! > /content/stage2.pid; sleep 5; echo started pid \$(cat /content/stage2.pid); tail -3 /content/stage2.log" </dev/null
