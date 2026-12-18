"""NUMA-affinity + cache-aware PD router for SGLang (sglang-router 0.3.2).

Two routing layers:
1. NUMA preference (soft, 3P+1D): the only decode server sits on NUMA1;
   the NUMA1 prefill group gets a larger in-flight cap so most KV
   transfers stay intra-NUMA, overflow spills to NUMA0 prefills (cross).
   GPU0-3 = NUMA0, GPU4-7 = NUMA1, PCIe P2P.
2. Cache affinity (soft): requests sharing a prompt prefix are routed to
   the group whose prefill already holds that prefix in its radix cache,
   mirroring the stock Rust router's cache_aware policy (approximate
   prefix tree over request text, match-ratio threshold, load-balance
   override). Falls back to least-in-flight group when no cache match.

Reuses MiniLB's request forwarding (bootstrap injection, dual dispatch,
streaming merge); select_pair() makes the initial least-loaded choice,
then generate/generate_stream retarget the pair by cache affinity before
dispatch (rewriting bootstrap_host/port accordingly).
"""

import argparse
import asyncio
import contextvars
import json
import logging
import random
import time
import urllib.parse
import zlib

import aiohttp
import sglang_router.mini_lb as mini_lb_mod
from fastapi import Request
from fastapi.responses import JSONResponse, PlainTextResponse
from sglang_router.mini_lb import MiniLoadBalancer, maybe_wrap_ipv6_address
from sglang_router.router_args import RouterArgs

logger = logging.getLogger("numa_pd_router")

# (prefill_url, prefill_bootstrap_port, decode_url) per routing group.
# 3P+1D layout: NUMA0 has P0(GPU0,1)+P2(GPU2,3); NUMA1 has P1(GPU4,5)+D(GPU6,7).
# P2 shares NUMA1's decode: its KV transfer crosses sockets (unavoidable with
# a single D). CAPS bounds each group's in-flight so overflow spills to the
# other group instead of piling onto the lone decode server.
GROUPS = [
    ("http://127.0.0.1:30001", 8998, "http://127.0.0.1:30004"),  # P0 NUMA0 -> D NUMA1 (cross)
    ("http://127.0.0.1:30003", 8999, "http://127.0.0.1:30004"),  # P1 NUMA1 -> D NUMA1 (local)
    ("http://127.0.0.1:30002", 8997, "http://127.0.0.1:30004"),  # P2 NUMA0 -> D NUMA1 (cross)
]
CAPS = [24, 40, 24]  # group1 carries the only local-NUMA pair, give it more

# select_pair() and the generate call run in the same asyncio task;
# ContextVar keeps the handoff safe under concurrent requests.
_pending_group = contextvars.ContextVar("pd_group", default=None)

_MASK = (1 << 64) - 1


class PrefixCache:
    """Approximate prefix tree: rolling hashes of fixed-size text chunks.

    Same idea as the Rust router's approximation tree, but chunk-hash
    keyed. match() returns the cached prefix ratio; insert() records the
    prompt's prefixes with timestamps for TTL/LRU eviction.
    """

    def __init__(self, chunk_chars=256, max_entries=200_000, ttl_secs=3600):
        self.chunk = chunk_chars
        self.max_entries = max_entries
        self.ttl = ttl_secs
        self.entries = {}  # rolling_hash -> last_seen (monotonic)

    def _hashes(self, text):
        h = 0
        for i in range(0, len(text) - self.chunk + 1, self.chunk):
            h = (h * 1000003 + zlib.crc32(text[i : i + self.chunk].encode())) & _MASK
            yield h

    def match(self, text):
        now = time.monotonic()
        matched = 0
        for h in self._hashes(text):
            t = self.entries.get(h)
            if t is None or now - t > self.ttl:
                break
            self.entries[h] = now
            matched += self.chunk
        return matched / len(text) if text else 0.0

    def insert(self, text):
        now = time.monotonic()
        for h in self._hashes(text):
            self.entries[h] = now
        if len(self.entries) > self.max_entries:
            oldest = sorted(self.entries, key=self.entries.get)[
                : self.max_entries // 10
            ]
            for h in oldest:
                del self.entries[h]


def request_text(req):
    """Flatten a /generate, /v1/chat/completions or /v1/completions body."""
    text = req.get("text")
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        return "\n".join(t for t in text if isinstance(t, str))
    prompt = req.get("prompt")
    if isinstance(prompt, str):
        return prompt
    messages = req.get("messages")
    if isinstance(messages, list):
        parts = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, list):  # multimodal parts
                content = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )
            parts.append(f"{m.get('role', '')}: {content}")
        return "\n".join(parts)
    return None  # input_ids-only requests: no text signal, keep load choice


class NumaPDLB(MiniLoadBalancer):
    def __init__(self, args, cache_threshold=0.3, balance_abs_threshold=16):
        super().__init__(args)
        self._inflight = [0] * len(GROUPS)
        self._caches = [PrefixCache() for _ in GROUPS]
        self.cache_threshold = cache_threshold
        self.abs_threshold = balance_abs_threshold

    def _validate_router_args(self, router_args):
        # Skip MiniLB's random-policy warning; pairing is NUMA+cache aware.
        if not router_args.pd_disaggregation:
            raise ValueError("NUMA PD router requires --pd-disaggregation")

    def _backend_headers(self):
        # Workers enforce --api-key; forward the same bearer downstream.
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def generate(self, modified_request, prefill_server, decode_server, endpoint):
        g, p, d = self._retarget(modified_request, self._consume_pending(prefill_server))
        try:
            return await self._authed_generate(modified_request, p, d, endpoint)
        finally:
            self._release(g)

    async def _authed_generate(self, req, p, d, endpoint):
        # Same dual-dispatch as MiniLB.generate, plus Authorization header.
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout)
        ) as session:
            headers = self._backend_headers()
            prefill_resp, decode_resp = await asyncio.gather(
                session.post(f"{p}/{endpoint}", json=req, headers=headers),
                session.post(f"{d}/{endpoint}", json=req, headers=headers),
            )
            ret = await decode_resp.json()
            from fastapi.responses import ORJSONResponse
            return ORJSONResponse(content=ret, status_code=decode_resp.status)

    def _least_loaded(self):
        # Relative fill against capacity; ignore caps only if all groups full.
        free = [i for i in range(len(GROUPS)) if self._inflight[i] < CAPS[i]]
        pool = free or list(range(len(GROUPS)))
        lo = min(self._inflight[i] / CAPS[i] for i in pool)
        return random.choice([i for i in pool if self._inflight[i] / CAPS[i] == lo])

    def select_pair(self):
        g = self._least_loaded()
        self._inflight[g] += 1
        _pending_group.set(g)
        return GROUPS[g]

    def _consume_pending(self, prefill_server):
        g = _pending_group.get()
        if g is None:  # defensive: derive from URL if context was lost
            g = next(i for i, grp in enumerate(GROUPS) if grp[0] == prefill_server)
        return g

    def _retarget(self, req, g0):
        """Cache-affinity group choice; rewrite bootstrap if group changes.

        P and D always come from the same GROUPS[g]: NUMA locality holds
        regardless of which group wins the cache comparison.
        """
        g = g0
        text = request_text(req)
        if text:
            ratios = [c.match(text) for c in self._caches]
            best = max(range(len(GROUPS)), key=lambda i: ratios[i])
            if (
                ratios[best] >= self.cache_threshold
                and self._inflight[best] < CAPS[best]
                and self._inflight[best]
                <= min(self._inflight) + self.abs_threshold
            ):
                g = best
            else:
                g = self._least_loaded()
            self._caches[g].insert(text)
            logger.info(
                "pd-affinity group=%d match=%s inflight=%s",
                g, [round(r, 2) for r in ratios], self._inflight,
            )
        if g != g0:
            self._inflight[g0] -= 1
            self._inflight[g] += 1
            p_url, bp, _ = GROUPS[g]
            host = maybe_wrap_ipv6_address(urllib.parse.urlparse(p_url).hostname)
            if isinstance(req.get("bootstrap_port"), list):
                n = len(req["bootstrap_port"])
                req["bootstrap_host"] = [host] * n
                req["bootstrap_port"] = [bp] * n
            else:
                req["bootstrap_host"] = host
                req["bootstrap_port"] = bp
        return g, GROUPS[g][0], GROUPS[g][2]

    def _release(self, g):
        self._inflight[g] -= 1

    async def generate_stream(self, modified_request, prefill_server, decode_server, endpoint="generate"):
        g, p, d = self._retarget(modified_request, self._consume_pending(prefill_server))
        resp = await self._authed_stream(modified_request, p, d, endpoint)
        original = resp.body_iterator

        async def counted():
            try:
                async for chunk in original:
                    yield chunk
            finally:
                self._release(g)

        resp.body_iterator = counted()
        return resp

    async def _authed_stream(self, req, p, d, endpoint):
        from fastapi.responses import StreamingResponse

        headers = self._backend_headers()

        async def stream_results():
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as session:
                prefill_resp, decode_resp = await asyncio.gather(
                    session.post(f"{p}/{endpoint}", json=req, headers=headers),
                    session.post(f"{d}/{endpoint}", json=req, headers=headers),
                )
                async for chunk in decode_resp.content.iter_chunked(64 * 1024):
                    yield chunk

        return StreamingResponse(stream_results(), media_type="text/event-stream")


# Non-text content parts. The checkpoint ships a vision tower, so image input
# would otherwise be accepted (it reached the image loader and 400'd on fetch).
# This deployment is text-only: reject such parts before any backend dispatch.
_NON_TEXT_PART_TYPES = {"image_url", "image", "input_image", "video_url", "video",
                        "input_audio", "audio_url", "audio"}


def _non_text_parts(body):
    """Return offending part types in an OpenAI-style request body, else []."""
    if not isinstance(body, dict):
        return []
    found = []
    for msg in body.get("messages") or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            found += [p.get("type") for p in content
                      if isinstance(p, dict) and p.get("type") in _NON_TEXT_PART_TYPES]
    return found


def install_gateway(api_key):
    """Auth middleware + text-only guard + /metrics aggregation on the MiniLB app."""
    app = mini_lb_mod.app
    open_paths = {"/health", "/health_generate", "/metrics", "/v1/models"}

    @app.middleware("http")
    async def text_only_guard(request: Request, call_next):
        # Only POST bodies can carry content parts; the streamable request body
        # is buffered and replayed so downstream handlers still see it.
        if request.method == "POST" and request.url.path not in open_paths:
            body_bytes = await request.body()
            try:
                offending = _non_text_parts(json.loads(body_bytes))
            except Exception:
                offending = []
            if offending:
                return JSONResponse(
                    status_code=400,
                    content={"error": {
                        "message": f"Text-only deployment: unsupported content part(s) {sorted(set(offending))}. "
                                   "Send messages[].content as a string.",
                        "type": "invalid_request_error", "code": "text_only"}},
                )

            # No receive override: Starlette caches the body from request.body(),
            # so downstream handlers read it from the cache. Overriding _receive
            # here broke SSE streaming (200 with zero bytes).
        return await call_next(request)

    @app.middleware("http")
    async def bearer_auth(request: Request, call_next):
        if api_key and request.url.path not in open_paths:
            auth = request.headers.get("Authorization", "")
            token = auth[7:] if auth.startswith("Bearer ") else request.headers.get("x-api-key", "")
            if token != api_key:
                return JSONResponse(
                    status_code=401,
                    content={"error": {"message": "Invalid or missing API key", "type": "auth_error"}},
                )
        return await call_next(request)

    # MiniLB's /v1/models forwards without auth; workers now require the key.
    # Replace that route with an authed fetch.
    app.router.routes = [
        r for r in app.router.routes
        if getattr(r, "path", None) != "/v1/models"
    ]

    @app.get("/v1/models")
    async def models():
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        url = mini_lb_mod.lb.prefill_urls[0]
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.get(f"{url}/v1/models", headers=headers) as r:
                from fastapi.responses import ORJSONResponse
                return ORJSONResponse(content=await r.json(), status_code=r.status)

    @app.get("/metrics")
    async def metrics():
        # Aggregate Prometheus text from all workers, prefixed by role.
        lb = mini_lb_mod.lb
        targets = [(f"prefill{i}", u) for i, u in enumerate(lb.prefill_urls)] + [
            (f"decode{i}", u) for i, u in enumerate(lb.decode_urls)
        ]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        lines = []
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async def fetch(role, url):
                try:
                    async with s.get(f"{url}/metrics", headers=headers) as r:
                        text = await r.text()
                    out = []
                    for ln in text.splitlines():
                        if ln.startswith("#"):
                            out.append(ln)
                        elif ln:
                            name, _, rest = ln.partition(" ")
                            if "{" in name:
                                base, _, labels = name.partition("{")
                                ln = f'{base}{{role="{role}",{labels} {rest}'
                            else:
                                ln = f'{name}{{role="{role}"}} {rest}'
                            out.append(ln)
                    return "\n".join(out)
                except Exception as e:
                    return f'# scrape failed role={role}: {e}'
            parts = await asyncio.gather(*(fetch(r, u) for r, u in targets))
        lines.extend(parts)
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


def main():
    parser = argparse.ArgumentParser(description="NUMA-affinity cache-aware SGLang PD router")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--request-timeout-secs", type=int, default=1800)
    parser.add_argument("--cache-threshold", type=float, default=0.3,
                        help="min cached prefix ratio to prefer the cached group")
    parser.add_argument("--balance-abs-threshold", type=int, default=16,
                        help="max in-flight lead of cached group before load overrides cache")
    parser.add_argument("--api-key-file", default=None,
                        help="file containing the bearer key; auth enforced when set")
    parser.add_argument("--topology-file", default=None,
                        help='JSON {"groups": [[prefill_url, bootstrap_port, decode_url], ...], "caps": [...]}')
    cli = parser.parse_args()

    if cli.topology_file:
        global GROUPS, CAPS
        topo = json.load(open(cli.topology_file))
        GROUPS = [tuple(g) for g in topo["groups"]]
        CAPS = list(topo.get("caps") or [64] * len(GROUPS))
        logger.info("topology loaded: %d groups caps=%s", len(GROUPS), CAPS)

    api_key = None
    if cli.api_key_file:
        api_key = open(cli.api_key_file).read().strip()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    args = RouterArgs(
        host=cli.host,
        port=cli.port,
        pd_disaggregation=True,
        mini_lb=True,
        policy="random",
        prefill_urls=[(p, bp) for p, bp, _ in GROUPS],
        decode_urls=[d for _, _, d in GROUPS],
        request_timeout_secs=cli.request_timeout_secs,
    )
    lb = NumaPDLB(args, cli.cache_threshold, cli.balance_abs_threshold)
    lb.api_key = api_key
    install_gateway(api_key)
    lb.start()


if __name__ == "__main__":
    main()
