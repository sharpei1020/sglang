// SGLang PD disaggregation, PM2-managed. Throughput-max profile.
// NUMA0: GPU0-3 (CPU 0-383)   NUMA1: GPU4-7 (CPU 384-767)
// Select topology with TOPOLOGY env var at pm2 start: 3p1d (default) | 2p2d | 1p1d
// Features: 256K ctx, /metrics, thinking on/off+effort tiers, tool calls,
// usage+cached_tokens, priority scheduling, bearer auth (router+workers),
// HiCache L2 (200GB/rank host pool).
const fs = require("fs");
const PY = "/home/ubuntu/miniconda3/envs/sglang/bin/python";
const MODEL = "/data/nv-model/Qwen3.8-27B-NVFP4";
const LOGDIR = "/data/deploy/logs";
const API_KEY = fs.readFileSync("/data/deploy/api_key.txt", "utf8").trim();
// Defaults are the A/B-measured optimum vs the 238.31 (8x RTX 5090) baseline.
// 2p2d + fp8_e4m3 KV + bfloat16 SSM + EAGLE/MTP: 4936 tok/s @c128 (5090: 3777).
// Each was A/B'd alone against a 2490 tok/s 3p1d baseline; see results_local/ab*.
const TOPOLOGY = process.env.TOPOLOGY || "2p2d";
const SPEC = process.env.SPEC || "1";                    // 1 = MTP/EAGLE speculative decode
const KV_DTYPE = process.env.KV_DTYPE || "fp8_e4m3";     // "" = auto (bf16)
const SSM_DTYPE = process.env.SSM_DTYPE || "bfloat16";   // "" = checkpoint default (fp32)
// Decode-only. Spec decode's hook defaults max_running_requests to 48
// (speculative_hook.py:440) and PD decode then sizes the mamba pool FROM that
// value, so --mamba-full-memory-ratio is inert here (A/B: 1.0 changed nothing).
// Setting this explicitly makes the pool grow to match.
const MAX_RUNNING = process.env.MAX_RUNNING || "";
// Decode-only. Static-memory budget as a fraction of total VRAM; the KV pool is
// carved out of what remains after weights + mamba state + cuda graphs.
// A/B at max_running=48: 0.85 -> 2,476,583 tok; 0.92 -> 2,799,644 (+13.0%);
// 0.95 -> 2,938,099 (+18.6%); 0.97 -> OOM at KV allocation, never reaches sizing.
// TPOT and throughput unchanged across 0.85/0.92/0.95 (within run-to-run noise).
// 0.95 loads and passes a sweep, but d0 later died with NCCL "Failed to CUDA
// calloc 10485760 bytes" -- headroom is too thin for runtime NCCL buffers, so
// 0.92 is the shipped value.
const MEM_FRACTION = process.env.MEM_FRACTION || "0.92";

function worker(name, numa, gpus, mode, port, bootstrapPort, tp = 2, hicacheSize = "200") {
  const args = [
    "-m", "sglang.launch_server",
    "--model-path", MODEL,
    "--served-model-name", "qwen3.8-27b-nvfp4",
    "--tp", String(tp),
    "--disaggregation-mode", mode,
    "--disaggregation-transfer-backend", "mooncake",
    "--host", "127.0.0.1",
    "--port", String(port),
    "--context-length", "262144",
    // Decode-only knob: the KV pool that matters for capacity is the decode one.
    "--mem-fraction-static", mode === "decode" ? MEM_FRACTION : "0.85",
    "--trust-remote-code",
    // Observability / product features
    "--enable-metrics",
    "--enable-cache-report",
    "--reasoning-parser", "qwen3",
    // Template auto-detects qwen3_coder format (function= / parameter= tags);
    // plain "qwen" (JSON-in-tag) silently drops this model's tool calls.
    "--tool-call-parser", "qwen3_coder",
    // Auth: workers only reachable via loopback; router forwards the key
    "--api-key", API_KEY,
  ];
  // MTP head ships in the checkpoint (text_config.mtp_num_hidden_layers=1);
  // no separate draft model needed. Same recipe as the 5090 baseline.
  // Must be on BOTH sides: decode-only caused 7463 retractions and -48%
  // throughput (draft KV layers mismatch the prefill bootstrap contract).
  if (SPEC === "1") {
    args.push("--speculative-algorithm", "EAGLE",
              "--speculative-num-steps", "3",
              "--speculative-eagle-topk", "1",
              "--speculative-num-draft-tokens", "4");
  }
  if (KV_DTYPE) args.push("--kv-cache-dtype", KV_DTYPE);
  if (SSM_DTYPE) args.push("--mamba-ssm-dtype", SSM_DTYPE);
  if (mode === "prefill") {
    args.push("--disaggregation-bootstrap-port", String(bootstrapPort));
    // Throughput: bigger prefill batches. SPF measured best for TTFT/throughput
    // (fcfs regressed 128-conc throughput 12%); priority scheduling stays on D
    // where queueing/preemption actually happens. Prefix affinity: router.
    // Baseline-measured best: 16K chunks + SPF + prefill cuda graph on.
    args.push("--chunked-prefill-size", "16384", "--max-prefill-tokens", "32768",
              "--schedule-policy", "shortest-prefill-first");
    // HiCache L2. Host pool must be several x the GPU pool (856K tok): at 96GB
    // (1.54M tok) every eviction flood also overflowed host, so an evicted
    // prefix was lost from both tiers and reloaded as a full recompute
    // (host_hit=0, 1.00x). At 200GB/rank (3.2M tok) host restore works:
    // 78K prefix evicted from GPU reloads in 1.48s vs 11.3s recompute (7.7x).
    // SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT tested and NOT needed (7.25x
    // without it); default incremental backup already covers GDN mamba state.
    args.push("--enable-hierarchical-cache",
              "--hicache-size", hicacheSize,
              // write_back: back up on GPU eviction only, so hot cache is not
              // taxed (write_through cost ~15% on no-reuse traffic).
              "--hicache-write-policy", "write_back",
              "--hicache-io-backend", "kernel",
              "--hicache-mem-layout", "page_first");
  } else {
    // Priority scheduling (fcfs-compatible): higher integer first.
    // No retraction-policy override: default length policy measured faster.
    args.push("--schedule-policy", "fcfs",
              "--enable-priority-scheduling");
    if (MAX_RUNNING) args.push("--max-running-requests", MAX_RUNNING);
  }
  return {
    name,
    script: "/usr/bin/numactl",
    args: [`--cpunodebind=${numa}`, `--membind=${numa}`, PY, ...args],
    env: {
      CUDA_VISIBLE_DEVICES: gpus,
      // mooncake-transfer-engine wheel links libcudart.so.12; env is CUDA 13.
      LD_LIBRARY_PATH: "/data/deploy/cuda12-compat",
      // SGLang JIT-kernel builds need nvcc + ninja (non-login PM2 env lacks them).
      PATH: "/home/ubuntu/miniconda3/envs/sglang/bin:/usr/local/cuda/bin:/usr/bin:/bin",
      CUDA_HOME: "/usr/local/cuda",
      // KV transfer: TCP loopback. SHM transport (MC_FORCE_SHM) fails on
      // device-memory KV on this build; NVLink IPC needs NVLink (absent).
      MOONCAKE_PROTOCOL: "tcp",
    },
    interpreter: "none",
    // Crash policy. Workers die from config/OOM faults (bad sizing, NCCL alloc,
    // lost GPU), never within the 15s window PM2's max_restarts guards, so that
    // cap alone would leave a dead worker stopped forever. Exponential backoff
    // instead: keep retrying forever, but slow down so a permanently broken
    // config does not hammer the GPUs.
    autorestart: true,
    max_restarts: 10,
    // exp_backoff overrides restart_delay (God.js:545), so only this is set.
    // PM2 caps it at 15s (God.js:544), so starting at 2s ramps
    // 2s -> 3s -> 4.5s -> 6.7s -> 10s -> 15s -> 15s...
    exp_backoff_restart_delay: 2000,
    kill_timeout: 30000,
    out_file: `${LOGDIR}/${name}.out.log`,
    error_file: `${LOGDIR}/${name}.err.log`,
    merge_logs: true,
    time: true,
  };
}

// Each topology: workers + router pairing (prefill, bootstrap, decode) + caps.
const TOPOLOGIES = {
  // 3 prefill (tp2) + 1 decode (tp2). D on NUMA1, so only P1 pairs locally.
  "3p1d": {
    workers: [
      worker("p0-numa0", 0, "0,1", "prefill", 30001, 8998),
      worker("p2-numa0", 0, "2,3", "prefill", 30002, 8997),
      worker("p1-numa1", 1, "4,5", "prefill", 30003, 8999),
      worker("d1-numa1", 1, "6,7", "decode", 30004),
    ],
    groups: [[30001, 8998, 30004], [30003, 8999, 30004], [30002, 8997, 30004]],
    caps: [24, 40, 24],
  },
  // 2 prefill + 2 decode, each P/D pair inside one NUMA node.
  "2p2d": {
    workers: [
      worker("p0-numa0", 0, "0,1", "prefill", 30001, 8998),
      worker("d0-numa0", 0, "2,3", "decode", 30004),
      worker("p1-numa1", 1, "4,5", "prefill", 30003, 8999),
      worker("d1-numa1", 1, "6,7", "decode", 30005),
    ],
    groups: [[30001, 8998, 30004], [30003, 8999, 30005]],
    caps: [64, 64],
  },
  // 1 prefill (tp4, NUMA0) + 1 decode (tp4, NUMA1): 4-GPU tensor parallel.
  "1p1d": {
    workers: [
      worker("p0-numa0", 0, "0,1,2,3", "prefill", 30001, 8998, 4),
      worker("d1-numa1", 1, "4,5,6,7", "decode", 30004, undefined, 4),
    ],
    groups: [[30001, 8998, 30004]],
    caps: [256],
  },
};

const topo = TOPOLOGIES[TOPOLOGY];
if (!topo) throw new Error(`unknown TOPOLOGY=${TOPOLOGY}`);
const TOPO_FILE = `/data/deploy/topology-${TOPOLOGY}.json`;
fs.writeFileSync(TOPO_FILE, JSON.stringify({
  groups: topo.groups.map(([p, bp, d]) => [`http://127.0.0.1:${p}`, bp, `http://127.0.0.1:${d}`]),
  caps: topo.caps,
}));

module.exports = {
  apps: [
    ...topo.workers,
    {
      name: "pd-router",
      script: "/data/deploy/numa_pd_router.py",
      interpreter: PY,
      args: [
        "--host", "0.0.0.0", "--port", "30000",
        "--cache-threshold", "0.3",
        "--balance-abs-threshold", "16",
        "--api-key-file", "/data/deploy/api_key.txt",
        "--topology-file", TOPO_FILE,
      ],
      autorestart: true,
      max_restarts: 10,
      // Router is stateless; fast first retry, same 15s-capped backoff ramp.
      exp_backoff_restart_delay: 2000,
      out_file: `${LOGDIR}/pd-router.out.log`,
      error_file: `${LOGDIR}/pd-router.err.log`,
      merge_logs: true,
      time: true,
    },
  ],
};
