"""Feature verification for the PD gateway: auth, thinking, tools, usage, priority, metrics."""
import json
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:30000"
KEY = open("/data/deploy/api_key.txt").read().strip()
H = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}


def post(path, body, headers=None, timeout=180):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), headers or H)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:200]


def get(path, headers=None, timeout=30):
    req = urllib.request.Request(BASE + path, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:200]


chat = lambda **kw: post("/v1/chat/completions", {"model": "qwen3.8-27b-nvfp4", "max_tokens": 200, **kw})
msg = lambda t: [{"role": "user", "content": t}]

# 1. auth
s, _ = post("/v1/chat/completions", {"model": "x", "messages": msg("hi")}, {"Content-Type": "application/json"})
print("1a no-key ->", s, "(expect 401)")
s, _ = post("/v1/chat/completions", {"model": "x", "messages": msg("hi")}, {"Content-Type": "application/json", "Authorization": "Bearer wrong"})
print("1b wrong-key ->", s, "(expect 401)")
s, _ = get("/health")
print("1c open /health ->", s, "(expect 200)")

# 2. thinking off
s, r = chat(messages=msg("1+1=?只回答数字"), chat_template_kwargs={"enable_thinking": False})
m = r["choices"][0]["message"]
print("2 thinking-off:", s, "| reasoning:", repr((m.get("reasoning_content") or "")[:30]), "| content:", repr(m["content"][:40]))

# 3. thinking on, tiers
for tier in ("low", "medium", "xhigh"):
    s, r = chat(messages=msg("9.11和9.9哪个大?"), chat_template_kwargs={"enable_thinking": True, "reasoning_effort": tier}, max_tokens=1500)
    m = r["choices"][0]["message"]
    rc = m.get("reasoning_content") or ""
    print(f"3 tier={tier}:", s, "| reasoning_len:", len(rc), "| usage.completion:", r["usage"]["completion_tokens"])

# 4. tool call
tools = [{"type": "function", "function": {"name": "get_weather", "description": "查询城市天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
s, r = chat(messages=msg("北京今天天气怎么样?用工具查"), tools=tools, chat_template_kwargs={"enable_thinking": False})
m = r["choices"][0]["message"]
print("4 tool-call:", s, "| tool_calls:", json.dumps(m.get("tool_calls"), ensure_ascii=False)[:160])

# 5. usage + cached tokens (same long prompt twice)
prefix = "资料:" + ("NUMA亲和与PD分离部署测试。" * 300)
s, r1 = chat(messages=[{"role": "system", "content": prefix}, {"role": "user", "content": "总结一句话"}], chat_template_kwargs={"enable_thinking": False})
s, r2 = chat(messages=[{"role": "system", "content": prefix}, {"role": "user", "content": "再总结一句话"}], chat_template_kwargs={"enable_thinking": False})
u1, u2 = r1["usage"], r2["usage"]
print("5 usage keys:", sorted(u1.keys()))
print("5 cached: run1 =", u1.get("prompt_tokens_details"), "run2 =", u2.get("prompt_tokens_details"))

# 6. priority accepted
s, r = chat(messages=msg("你好"), priority=10, chat_template_kwargs={"enable_thinking": False})
print("6 priority=10 ->", s)

# 7. metrics
s, body = get("/metrics")
text = body.decode() if isinstance(body, bytes) else str(body)
names = [l.split("{")[0].split(" ")[0] for l in text.splitlines() if l and not l.startswith("#")]
sgl = sorted(set(n for n in names if n.startswith("sglang")))
print("7 metrics:", s, "| sglang metric families:", len(sgl), "| roles:", sorted(set(l.split('role="')[1].split('"')[0] for l in text.splitlines() if 'role="' in l)))
print("7 sample:", sgl[:6])

# 8. 256K context accepted (probe with ~70K tokens input, tiny output)
long_text = "测试长上下文。" * 20000  # ~70K tokens via qwen tokenizer
s, r = chat(messages=msg(long_text + "\n上面重复了什么话?只答那句话"), max_tokens=30, chat_template_kwargs={"enable_thinking": False})
print("8 longctx:", s, "| prompt_tokens:", r["usage"]["prompt_tokens"] if s == 200 else r)
