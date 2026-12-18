#!/bin/bash
# Switch PD topology and wait until all workers + router are ready.
# usage: switch_topology.sh {3p1d|2p2d|1p1d}
set -e
export PATH="$HOME/.npm-global/bin:$PATH"
TOPO="$1"
cd /data/deploy
# Delete by explicit name: pm2 keeps an app whose name is absent from the new
# config, which would leave a stale worker holding GPUs of the new topology.
pm2 delete p0-numa0 p1-numa1 p2-numa0 d0-numa0 d1-numa1 pd-router >/dev/null 2>&1 || true
sleep 5
TOPOLOGY="$TOPO" pm2 start ecosystem.config.js >/dev/null 2>&1
echo "topology=$TOPO started; waiting for readiness..."
PORTS=$(TOPOLOGY="$TOPO" node -e "const c=require('./ecosystem.config.js');console.log(c.apps.filter(a=>a.name!=='pd-router').map(a=>{const i=a.args.indexOf('--port');return i>0?a.args[i+1]:''}).join(' '))")
for i in $(seq 1 90); do
  ok=1
  for p in $PORTS 30000; do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$p/health" || true)
    [ "$code" = "200" ] || ok=0
  done
  if [ "$ok" = "1" ]; then
    echo "READY after ${i}x10s: ports $PORTS + router 30000"
    pm2 ls | awk 'NR>3 && NF>10 {print $4, $14, $16, $18}'
    exit 0
  fi
  sleep 10
done
echo "TIMEOUT waiting for readiness"
pm2 ls
exit 1
