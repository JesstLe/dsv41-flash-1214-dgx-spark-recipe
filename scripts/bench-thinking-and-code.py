#!/usr/bin/env python3
"""
Reproducible thinking-ON concurrency (C=1..4 prose) and coding (C=1) throughput benchmark.
Matches the README's SparkDash Prose (T=1.0, top_k=20, thinking ON) and Code (T=0.7) setups.

Usage:
  python3 scripts/bench-thinking-and-code.py --url http://127.0.0.1:8080 --model DeepSeek-V4.1-Flash-1214-DERISKED
"""
import argparse
import concurrent.futures
import json
import time
import urllib.request

PROSE_PROMPTS = [
    "Write a detailed essay explaining how modern operating system virtual memory and page tables work, including TLB shootdowns and huge pages.",
    "Explain the architecture of distributed consensus protocols like Raft and Paxos, comparing leader election, log replication, and failure recovery.",
    "Describe the complete lifecycle of an HTTPS request from DNS resolution and TLS 1.3 handshake to HTTP/2 multiplexing and congestion control.",
    "Write a thorough technical overview of modern GPU memory hierarchies, warp scheduling, tensor cores, and why LLM decoding is memory-bandwidth bound.",
]

CODE_PROMPT = (
    "Write a complete, well-commented Python implementation of an async HTTP/1.1 "
    "connection pool with keep-alive, per-host concurrency limits, retries with "
    "exponential backoff, and unit tests."
)


def run_one(url: str, model: str, api_key: str, prompt: str, temp: float, top_k: int, max_tokens: int, thinking: bool):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    t0 = time.perf_counter()
    t_first = None
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and t_first is None:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    t_first = time.perf_counter()
    t_end = time.perf_counter()
    comp = int(usage.get("completion_tokens", 0) or 0)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_s = max((t_end - (t_first or t0)), 1e-6)
    tps = max(comp - 1, 0) / gen_s if comp > 1 else 0.0
    return {"t0": t0, "t_first": t_first or t0, "t_end": t_end, "ttft": ttft, "comp": comp, "tps": tps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214-DERISKED")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--prose-tokens", type=int, default=512)
    ap.add_argument("--code-tokens", type=int, default=768)
    args = ap.parse_args()

    print(f"=== Prose (T=1.0, top_k=20, thinking ON, max_tokens={args.prose_tokens}) C=1..4 ===")
    for c in (1, 2, 3, 4):
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(run_one, args.url, args.model, args.api_key, PROSE_PROMPTS[i], 1.0, 20, args.prose_tokens, True)
                for i in range(c)
            ]
            res = [f.result() for f in futs]
        total_tok = sum(r["comp"] for r in res)
        first_any = min(r["t_first"] for r in res)
        last_any = max(r["t_end"] for r in res)
        agg = total_tok / max(last_any - first_any, 1e-6)
        per_s = sum(r["tps"] for r in res) / len(res)
        mean_ttft = sum(r["ttft"] for r in res) / len(res) * 1000
        print(f"C={c}: aggregate={agg:.1f} tok/s | per-stream={per_s:.1f} tok/s | TTFT={mean_ttft:.0f} ms | tokens={[r['comp'] for r in res]}")

    print(f"\n=== Code (T=0.7, top_k=20, thinking ON, max_tokens={args.code_tokens}) C=1 ===")
    rc = run_one(args.url, args.model, args.api_key, CODE_PROMPT, 0.7, 20, args.code_tokens, True)
    print(f"Code C=1: {rc['tps']:.1f} tok/s | TTFT={rc['ttft']*1000:.0f} ms | tokens={rc['comp']}")


if __name__ == "__main__":
    main()
