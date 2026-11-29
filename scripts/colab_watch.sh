#!/usr/bin/env bash
# Keep a Colab session alive and report a detached Stage 2 run's step changes.
#
# Usage: scripts/colab_watch.sh <session> [interval_seconds] [log_path]
#
# Every interval: ping the kernel (restart-kernel + retry when the websocket drops), then read
# the last "[stage2]" line of the run log. Prints one line only when that step line changes,
# and exits 0 on "ALL STEPS COMPLETE", 1 on FAILED/BLOCKED or a lost session. Built to run
# under the agent's Monitor tool, so each printed line is one event.
set -uo pipefail

session="${1:?usage: colab_watch.sh <session> [interval_seconds] [log_path]}"
interval="${2:-600}"
log_path="${3:-/content/stage2.log}"
ping_file="$(mktemp -t colab_ping).py"
echo 'print(1)' > "$ping_file"
trap 'rm -f "$ping_file"' EXIT

ping_kernel() {
  for _ in 1 2 3; do
    [ "$(timeout 60 colab exec -s "$session" --timeout 30 -f "$ping_file" 2>&1 | tail -1)" = "1" ] && return 0
    timeout 90 colab restart-kernel -s "$session" >/dev/null 2>&1
  done
  return 1
}

last=""
while true; do
  if ! colab sessions 2>/dev/null | grep -q "\[$session\]"; then
    echo "[watch] session $session is gone"; exit 1
  fi
  ping_kernel || echo "[watch] kernel ping failing after 3 restarts (detached run unaffected)"
  line="$(timeout 60 colab ssh -s "$session" -- "grep '\[stage2\]' $log_path | tail -1" 2>/dev/null | cut -c1-160)"
  if [ -n "$line" ] && [ "$line" != "$last" ]; then
    echo "$(date '+%H:%M') $line"
    last="$line"
  fi
  case "$line" in
    *"ALL STEPS COMPLETE"*) exit 0 ;;
    *FAILED*|*BLOCKED*) exit 1 ;;
  esac
  sleep "$interval"
done
