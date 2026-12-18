#!/bin/bash
# Health watchdog for the SGLang PD fleet.
#
# Why this exists: PM2's autorestart only fires when a process *exits*. A worker
# that is alive but wedged (dead GPU context, stuck mooncake transfer, host
# pool exhausted) never exits, so PM2 will happily leave it serving 500s. This
# probes the actual HTTP endpoints and restarts a worker that stops answering.
#
# Deliberately conservative: a worker must fail CONSECUTIVE_FAILS probes in a
# row before being touched, so a slow prefill under load is never mistaken for
# a hang. Probes use /health (no inference), so they are cheap.
#
# Managed by systemd: sglang-watchdog.timer (see install in README comments).

export PATH="$HOME/.npm-global/bin:$PATH"

FAIL_THRESHOLD="${FAIL_THRESHOLD:-3}"
PROBE_TIMEOUT="${PROBE_TIMEOUT:-8}"
LOG=/data/deploy/logs/watchdog.log
# A worker needs ~4-5 min to load a 27B model and size its pools. Without a
# grace period the failure counter fires mid-load, restarts the worker, and the
# restart storm means it never finishes -- observed live: p0/p1 hit 4 restarts
# each and never reached /health. Probes during the grace period are logged but
# never counted.
GRACE_SECONDS="${GRACE_SECONDS:-600}"

# Worker name -> port. Must match ecosystem.config.js for TOPOLOGY=2p2d.
declare -A PORTS=(
  [p0-numa0]=30001
  [p1-numa1]=30003
  [d0-numa0]=30004
  [d1-numa1]=30005
  [pd-router]=30000
)
# /run is root-owned and the unit runs as ubuntu, so keep state under the
# deploy dir (tmpfs would be nicer but needs a root-created dir).
STATE_DIR=/data/deploy/watchdog-state
mkdir -p "$STATE_DIR"

log() { echo "$(date '+%Y-%m-%dT%H:%M:%S') $*" >> "$LOG"; }

# Router being down is the user-visible outage: restart it first and separately
# from workers, because restarting workers while the router is down does not
# help anyone.
probe() {
  local port=$1
  local code
  code=$(curl -s -o /dev/null -m "$PROBE_TIMEOUT" -w '%{http_code}' \
         "http://127.0.0.1:${port}/health" 2>/dev/null)
  [ "$code" = "200" ]
}

restart_app() {
  local name=$1 reason=$2
  log "RESTART $name ($reason)"
  # --silent: the default output is an ASCII table that would swamp the log.
  pm2 restart "$name" --silent >> "$LOG" 2>&1
}

for name in "${!PORTS[@]}"; do
  port=${PORTS[$name]}
  f="$STATE_DIR/$name.fails"

  if probe "$port"; then
    # Healthy: clear any accumulated failure count.
    [ -f "$f" ] && rm -f "$f"
    continue
  fi

  # PM2 already restarting it, or intentionally stopped? Do not fight PM2.
  status=$(pm2 jlist 2>/dev/null | python3 -c "
import json,sys
try:
    for p in json.load(sys.stdin):
        if p['name']=='$name':
            print(p['pm2_env']['status']); break
    else:
        print('missing')
except Exception:
    print('unknown')
" 2>/dev/null)

  case "$status" in
    online)
      # Uptime since PM2 (re)started this process. A process that is still
      # loading its model is "online" but not serving yet.
      up_ms=$(pm2 jlist 2>/dev/null | python3 -c "
import json,sys,time
try:
    for p in json.load(sys.stdin):
        if p['name']=='$name':
            env=p['pm2_env']
            started=env.get('pm_uptime') or env.get('created_at')
            print(int(time.time()*1000)-int(started) if started else -1); break
    else:
        print(-1)
except Exception:
    print(-1)
" 2>/dev/null)

      if [ "${up_ms:--1}" -ge 0 ] && [ "$up_ms" -lt "$((GRACE_SECONDS * 1000))" ]; then
        log "GRACE $name port=$port uptime=$((up_ms/1000))s < ${GRACE_SECONDS}s (loading, not counted)"
        rm -f "$f"
        continue
      fi

      n=$(cat "$f" 2>/dev/null || echo 0)
      n=$((n + 1))
      echo "$n" > "$f"
      log "FAIL $name port=$port count=$n/$FAIL_THRESHOLD status=$status uptime=$((up_ms/1000))s"
      if [ "$n" -ge "$FAIL_THRESHOLD" ]; then
        restart_app "$name" "health probe failed ${n}x consecutively"
        rm -f "$f"
      fi
      ;;
    *)
      # launching / stopped / errored / missing: PM2 owns the lifecycle here.
      log "SKIP $name port=$port status=$status (PM2 managing lifecycle)"
      ;;
  esac
done
