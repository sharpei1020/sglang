# RTX PRO 5000 Blackwell: PD-disaggregated Qwen3.8-27B-NVFP4

Deployment layer for 8× RTX PRO 5000 (72GB, sm_120) on a 2-socket host.
Engine is stock SGLang 1.0.0; nothing here patches engine source.

## Why this exists

The stock `sglang-router` picks any prefill and any decode for a request. On a
two-socket host that sends KV across the CPU interconnect even when a
same-socket pair is idle. This router constrains P and D to the same NUMA
group, and picks the group by prompt-prefix cache affinity so a warm prefix
stays on the prefill that holds it.

It also fixes two things that cost real traffic here: a watchdog that
restarted prefills mid-load (restart storm, service never came up), and a
streaming regression from a naive body-replay middleware.

## Layout

```
NUMA0 (CPU 0-383)              NUMA1 (CPU 384-767)
  GPU0,1  p0  prefill :30001     GPU4,5  p1  prefill :30003
  GPU2,3  d0  decode  :30004     GPU6,7  d1  decode  :30005
```

`topology-2p2d.json` (shipped default) pairs each prefill with the decode on
its own socket, so no KV transfer crosses NUMA. `topology-3p1d.json` and
`topology-1p1d.json` are alternatives for TTFT-heavy and throughput-heavy
workloads; see the measurements below.

## Files

| File | Role |
| --- | --- |
| `numa_pd_router.py` | Router: NUMA-locked P/D pairing, cache affinity, text-only guard, auth, `/metrics` aggregation |
| `ecosystem.config.js` | PM2 process spec for all workers + router |
| `topology-*.json` | Group/cap definitions consumed by `--topology-file` |
| `switch_topology.sh` | Deletes every app by name, then starts the new topology |
| `watchdog.sh` + `.service`/`.timer` | Health probe and restart every 30s |
| `verify_features.py` | Feature regression: auth, thinking, tools, usage, priority, metrics |

## Two bugs worth knowing about

**Watchdog restart storm.** A health probe that counts failures while a worker
is still loading its weights never lets it finish: 27B prefill takes ~4 min,
three 30s failures trigger a restart, repeat. `GRACE_SECONDS=600` measures
uptime from PM2 and does not count failures during load. Without it, prefills
were restarted 4-5 times and the service stayed down.

**SSE regression from body replay.** `await request.body()` already caches the
body in Starlette. Overriding `request._receive` to replay it broke streaming
outright — HTTP 200 with zero bytes, and every benchmark number silently
invalid (TTFT 0, 340k tok/s). The guard reads the cached body and leaves
`_receive` alone.

## Measured (1024 in / 1024 out, public internet client, RTT ~170ms)

Shipped config: 2p2d, fp8_e4m3 KV, bfloat16 SSM, EAGLE/MTP, `mem-fraction-static 0.92`.

| Concurrency | Output tok/s | TTFT mean (ms) | TPOT mean (ms) |
| --- | --- | --- | --- |
| 1 | 200 | 272 | 4.74 |
| 16 | 2567 | 430 | 5.54 |
| 64 | 4896 | 2695 | 9.17 |
| 128 | 4837 | 7981 | 11.19 |
| 256 | 5076 | 8080 | 10.94 |

Against an 8× RTX 5090 baseline (stronger per-GPU: 170 vs 110 SMs, 1792 vs
1109 GB/s), this host reaches +18% output throughput at concurrency 16 and
+28% at 128, with TPOT 31% lower.

Each knob was A/B'd alone against a 2490 tok/s baseline:

| Change | Effect at c128 |
| --- | --- |
| bfloat16 SSM dtype | +31% throughput, TPOT −22% |
| fp8_e4m3 KV | +6%, KV pool 856K → 1.71M tokens |
| 2p2d over 3p1d | 3258 → 3999 tok/s |
| EAGLE/MTP on top | 3999 → 4936 tok/s, TPOT 14.59 → 9.71 |

## Knobs that do not work here

- `--mamba-full-memory-ratio`: inert on PD decode. Decode takes the
  `from_max_running_requests` sizing branch, which does not read it (A/B at
  1.0 changed every sizing number by zero).
- `--max-running-requests` 64 / 96: throughput gain inside run-to-run noise,
  TPOT 27-66% worse, KV pool −8% to −23%. At 32 the decode OOMs during KV
  allocation and never reaches sizing.
- `SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT`: no effect (7.67× with, 7.25×
  without — within noise).
- HiCache host pool at 96GB/rank: appears to do nothing, because the host pool
  (1.54M tokens) barely exceeds the GPU pool (856K) and any eviction pressure
  evicts the warm prefix from both tiers. At 200GB/rank it restores from host
  (11.3s → 1.48s, `host_hit=78912`).

## Host requirements

The scripts assume `/data/deploy` as the working directory, a `sglang` conda
env at `/home/ubuntu/miniconda3/envs/sglang`, the model under
`/data/nv-model`, and an API key at `/data/deploy/api_key.txt` (mode 600,
never committed). Adjust the constants at the top of
`ecosystem.config.js` and `watchdog.sh` for other hosts.

`switch_topology.sh` deletes apps by name because PM2 keeps a same-named app
alive across restarts; a stale worker holding a GPU makes the new topology
OOM on startup.
