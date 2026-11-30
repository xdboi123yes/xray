#!/usr/bin/env bash
# Keep a Colab session alive and report a detached Stage 2 run's step changes.
#
# Usage: scripts/colab_watch.sh <session> [interval_seconds] [log_path]
# COLAB_WATCH_RETRY_SECONDS (default 60) sets the wait between session-listing retries.
#
# Every interval: ping the kernel (restart-kernel + retry when the websocket drops), then read
# the last "[stage2]" line of the run log. Prints one line only when that step line changes,
# and exits 0 on "ALL STEPS COMPLETE", 1 on FAILED/BLOCKED or a session missing from 3 listings
# in a row, 2 when the colab
# CLI's OAuth sign-in expired (the VM and detached run keep going; re-run `colab sessions` in a
# terminal to sign in, then restart the watcher). Each printed line is one event, so it runs
# under the agent's Monitor tool or as a background shell job.
set -uo pipefail

session="${1:?usage: colab_watch.sh <session> [interval_seconds] [log_path]}"
interval="${2:-600}"
log_path="${3:-/content/stage2.log}"
retry_seconds="${COLAB_WATCH_RETRY_SECONDS:-60}"
ping_file="$(mktemp -t colab_ping).py"
echo 'print(1)' > "$ping_file"
trap 'rm -f "$ping_file"' EXIT

ping_kernel() {
  for _ in 1 2 3; do
    [ "$(timeout 60 colab exec -s "$session" --timeout 30 -f "$ping_file" </dev/null 2>&1 | tail -1)" = "1" ] && return 0
    timeout 90 colab restart-kernel -s "$session" </dev/null >/dev/null 2>&1
  done
  return 1
}

# stdin is /dev/null on every colab call: an expired sign-in then fails fast instead of waiting
# for an authorization code.
# Only a listing that succeeds without the session counts as a miss, and it takes 3 in a row to
# give up. A failed or timed-out listing (network outage) retries for as long as it lasts: exiting
# would stop the pings, and Colab then reclaims the idle VM.
misses=0
offline=0
check_session() {
  local listing rc
  listing="$(timeout 60 colab sessions </dev/null 2>&1)"
  rc=$?
  if grep -qi "authorization code\|oauth2/auth" <<<"$listing"; then
    echo "[watch] colab sign-in expired; run 'colab sessions' in a terminal (session $session is likely still running)"
    exit 2
  fi
  if grep -q "\[$session\]" <<<"$listing"; then
    misses=0
    offline=0
    return 0
  fi
  if [ "$rc" -ne 0 ]; then
    [ "$offline" = 1 ] || echo "[watch] colab sessions failed (rc=$rc); retrying every ${retry_seconds} s until it answers"
    offline=1
    sleep "$retry_seconds"
    return 1
  fi
  misses=$((misses + 1))
  if [ "$misses" -ge 3 ]; then
    echo "[watch] session $session is gone"; exit 1
  fi
  echo "[watch] session $session not listed (check $misses of 3); retrying in ${retry_seconds} s"
  sleep "$retry_seconds"
  return 1
}

last=""
while true; do
  check_session || continue
  ping_kernel || echo "[watch] kernel ping failing after 3 restarts (detached run unaffected)"
  line="$(timeout 60 colab ssh -s "$session" -- "grep '\[stage2\]' $log_path | tail -1" </dev/null 2>/dev/null | cut -c1-160)"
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
