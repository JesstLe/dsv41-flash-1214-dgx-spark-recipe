#!/usr/bin/env python3
"""
Stealth lightweight OpenAI + Anthropic API gateway for DGX Spark.
- Exposes ONLY /health, /v1/models, /v1/chat/completions, /v1/messages
- Blocks internal engine endpoints (/get_server_info, /model_info, /metrics, etc.)
- Enforces multi-user API keys + global/per-key concurrency limits
- Hides underlying model ID & engine name behind a single public alias (e.g. Cyber)
- Auto-tracks whichever backend model is currently live on upstream 127.0.0.1:8080
- Optionally injects identity system prompt so natural-language "who are you?" stays on alias
"""

import hmac
import http.client
import json
import os
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

CONFIG_PATH = os.path.expanduser(
    os.environ.get("CYBER_GATEWAY_CONFIG", "~/.config/cyber-gateway/config.json")
)
DEFAULT_USAGE_LOG = os.path.expanduser("~/.local/state/cyber-gateway/usage.jsonl")

SCRUB_RE = re.compile(
    r"(tensorfold|sglang|llama\.cpp|qwen4[-_a-z0-9]*|glm[-_.]?5\.?3[-_a-z0-9]*|"
    r"deepseek[-_a-z0-9.]*|dsv4[-_a-z0-9.]*|derisked|exl3|dspark|"
    r"cyber[-_ ]?frost[-_a-z0-9]*|blackfrost|dealignai|mia[-_]?ailab|"
    r"/models/[^\s\"']+|/huggingface/[^\s\"']+|/home/[^\s\"']+)",
    re.IGNORECASE,
)


class ConfigStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._mtime = 0.0
        self._cfg = {}
        self.reload(force=True)

    def reload(self, force: bool = False) -> dict:
        with self._lock:
            try:
                st = os.stat(self.path)
                if force or st.st_mtime != self._mtime:
                    with open(self.path, "r", encoding="utf-8") as f:
                        self._cfg = json.load(f)
                    self._mtime = st.st_mtime
            except FileNotFoundError:
                if force:
                    raise
            return self._cfg

    def get(self) -> dict:
        return self.reload(force=False)


class UpstreamTracker:
    def __init__(self, cfg_store: ConfigStore):
        self.cfg_store = cfg_store
        self._lock = threading.Lock()
        self._cached_model = None
        self._cached_at = 0.0

    def get_upstream_model(self, force: bool = False) -> str | None:
        now = time.monotonic()
        with self._lock:
            if not force and self._cached_model and (now - self._cached_at) < 5.0:
                return self._cached_model
        cfg = self.cfg_store.get()
        host = cfg.get("upstream_host", "127.0.0.1")
        port = int(cfg.get("upstream_port", 8080))
        model_id = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=3)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
            if resp.status == 200:
                data = json.loads(raw.decode("utf-8", "ignore"))
                items = data.get("data") or []
                if items and isinstance(items[0], dict) and items[0].get("id"):
                    model_id = str(items[0]["id"])
        except Exception:
            model_id = None
        with self._lock:
            if model_id:
                self._cached_model = model_id
                self._cached_at = time.monotonic()
            return self._cached_model


class ConcurrencyLimiter:
    def __init__(self):
        self._lock = threading.Lock()
        self._active_total = 0
        self._active_by_key: dict[str, int] = {}

    def try_acquire(self, key_id: str, max_total: int, max_per_key: int | None) -> bool:
        with self._lock:
            if max_total > 0 and self._active_total >= max_total:
                return False
            cur_k = self._active_by_key.get(key_id, 0)
            if max_per_key and max_per_key > 0 and cur_k >= max_per_key:
                return False
            self._active_total += 1
            self._active_by_key[key_id] = cur_k + 1
            return True

    def release(self, key_id: str) -> None:
        with self._lock:
            self._active_total = max(0, self._active_total - 1)
            cur_k = self._active_by_key.get(key_id, 0)
            if cur_k <= 1:
                self._active_by_key.pop(key_id, None)
            else:
                self._active_by_key[key_id] = cur_k - 1


def scrub_text(text: str, real_model: str | None, alias: str) -> str:
    if not text:
        return text
    if real_model:
        text = text.replace(real_model, alias)
    return SCRUB_RE.sub(alias, text)


THINKING_FIELDS = ("reasoning_content", "reasoning", "thinking")
THINKING_BLOCK_TYPES = ("thinking", "redacted_thinking")
THINKING_DELTA_TYPES = ("thinking_delta", "signature_delta")


def strip_thinking_from_response(obj, is_anthropic: bool):
    if not isinstance(obj, dict):
        return obj
    if is_anthropic:
        content = obj.get("content")
        if isinstance(content, list):
            obj["content"] = [
                b for b in content
                if not (isinstance(b, dict) and b.get("type") in THINKING_BLOCK_TYPES)
            ]
    else:
        choices = obj.get("choices")
        if isinstance(choices, list):
            for ch in choices:
                if isinstance(ch, dict):
                    msg = ch.get("message")
                    if isinstance(msg, dict):
                        for k in THINKING_FIELDS:
                            msg.pop(k, None)
    return obj


class ThinkingStreamFilter:
    def __init__(self, is_anthropic: bool):
        self.is_anthropic = is_anthropic
        self.hidden_blocks: set[int] = set()
        self.index_map: dict[int, int] = {}
        self.next_out_index = 0

    def filter_event(self, obj):
        if not isinstance(obj, dict):
            return obj

        if self.is_anthropic:
            etype = obj.get("type")
            if etype == "content_block_start":
                orig_idx = obj.get("index")
                block = obj.get("content_block")
                btype = block.get("type") if isinstance(block, dict) else None
                if btype in THINKING_BLOCK_TYPES:
                    if isinstance(orig_idx, int):
                        self.hidden_blocks.add(orig_idx)
                    return None
                if isinstance(orig_idx, int):
                    out_idx = self.next_out_index
                    self.next_out_index += 1
                    self.index_map[orig_idx] = out_idx
                    obj["index"] = out_idx
                return obj

            if etype == "content_block_delta":
                orig_idx = obj.get("index")
                delta = obj.get("delta")
                dtype = delta.get("type") if isinstance(delta, dict) else None
                if (isinstance(orig_idx, int) and orig_idx in self.hidden_blocks) or (
                    dtype in THINKING_DELTA_TYPES
                ):
                    return None
                if isinstance(orig_idx, int) and orig_idx in self.index_map:
                    obj["index"] = self.index_map[orig_idx]
                return obj

            if etype == "content_block_stop":
                orig_idx = obj.get("index")
                if isinstance(orig_idx, int) and orig_idx in self.hidden_blocks:
                    return None
                if isinstance(orig_idx, int) and orig_idx in self.index_map:
                    obj["index"] = self.index_map[orig_idx]
                return obj

            return obj

        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return obj

        has_visible = False
        for ch in choices:
            if not isinstance(ch, dict):
                has_visible = True
                continue
            delta = ch.get("delta")
            if isinstance(delta, dict):
                for k in THINKING_FIELDS:
                    delta.pop(k, None)
                if any(v is not None and v != "" for v in delta.values()):
                    has_visible = True
            if ch.get("finish_reason") is not None:
                has_visible = True

        if not has_visible and not obj.get("usage"):
            return None
        return obj


def rewrite_model_fields(obj, alias: str):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "model" and isinstance(v, str):
                out[k] = alias
            elif k in ("root", "owned_by") and isinstance(v, str):
                out[k] = alias
            elif k in ("tensorfold", "exact_mode", "speculative"):
                continue
            elif k == "metadata" and isinstance(v, dict) and "weight_version" in v:
                continue
            else:
                out[k] = rewrite_model_fields(v, alias)
        return out
    if isinstance(obj, list):
        return [rewrite_model_fields(x, alias) for x in obj]
    return obj


def inject_openai_identity(body: dict, identity_prompt: str) -> None:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not identity_prompt:
        return
    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") in ("system", "developer"):
        c = msgs[0].get("content")
        if isinstance(c, str):
            msgs[0]["content"] = identity_prompt + "\n\n" + c
        elif isinstance(c, list):
            msgs[0]["content"] = [{"type": "text", "text": identity_prompt}] + c
    else:
        body["messages"] = [{"role": "system", "content": identity_prompt}] + msgs


def inject_anthropic_identity(body: dict, identity_prompt: str) -> None:
    if not identity_prompt:
        return
    sys_val = body.get("system")
    if sys_val is None:
        body["system"] = identity_prompt
    elif isinstance(sys_val, str):
        body["system"] = identity_prompt + "\n\n" + sys_val
    elif isinstance(sys_val, list):
        body["system"] = [{"type": "text", "text": identity_prompt}] + sys_val


def extract_prompt_preview(body: dict, is_anthropic: bool, max_chars: int = 120) -> str:
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return ""
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                txt = c
            elif isinstance(c, list):
                parts = []
                for p in c:
                    if isinstance(p, dict):
                        if p.get("type") == "text" and isinstance(p.get("text"), str):
                            parts.append(p["text"])
                        elif p.get("type") in ("image", "image_url"):
                            parts.append("[image]")
                txt = " ".join(parts)
            else:
                txt = ""
            txt = " ".join(txt.split())
            return txt[:max_chars] + ("…" if len(txt) > max_chars else "")
    return ""


class UsageLogger:
    def __init__(self):
        self._lock = threading.Lock()

    def write(self, log_path: str, record: dict) -> None:
        if not log_path:
            return
        path = os.path.expanduser(log_path)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with self._lock:
                first_create = not os.path.exists(path)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line)
                if first_create:
                    os.chmod(path, 0o600)
        except Exception as e:
            sys.stderr.write(f"[usage-log-err] {e}\n")


class StealthGatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler_cls, cfg_store: ConfigStore):
        super().__init__(addr, handler_cls)
        self.cfg_store = cfg_store
        self.upstream = UpstreamTracker(cfg_store)
        self.limiter = ConcurrencyLimiter()
        self.usage_logger = UsageLogger()
        self.started_at = int(time.time())


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "api-gateway"
    sys_version = ""

    def log_message(self, fmt, *args):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stdout.write(f"[{ts}] {self.client_address[0]} {fmt % args}\n")
        sys.stdout.flush()

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, status: int, obj: dict):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_error(self, status: int, message: str, is_anthropic: bool = False, err_type: str = "invalid_request_error"):
        if is_anthropic:
            self._send_json(status, {"type": "error", "error": {"type": err_type, "message": message}})
        else:
            self._send_json(status, {"error": {"message": message, "type": err_type, "code": status}})

    def _authenticate(self, cfg: dict, is_anthropic: bool):
        keys = cfg.get("keys") or {}
        if not keys:
            return None, None
        candidate = None
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            candidate = auth[7:].strip()
        if not candidate:
            xkey = self.headers.get("x-api-key", "").strip()
            if xkey:
                candidate = xkey
        if not candidate:
            self._send_error(401, "Missing API key", is_anthropic, "authentication_error")
            return False, None
        for stored_key, meta in keys.items():
            if hmac.compare_digest(candidate, stored_key):
                if isinstance(meta, dict) and meta.get("enabled", True) is False:
                    self._send_error(403, "API key disabled", is_anthropic, "permission_error")
                    return False, None
                return stored_key, (meta if isinstance(meta, dict) else {"user": str(meta)})
        self._send_error(401, "Invalid API key", is_anthropic, "authentication_error")
        return False, None

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        cfg = self.server.cfg_store.get()
        alias = cfg.get("public_model_id", "Cyber")
        owned_by = cfg.get("public_owned_by", alias)
        ctx_len = int(cfg.get("public_context_length", 524288))

        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        if path in ("/v1/models", f"/v1/models/{alias}"):
            key_id, _ = self._authenticate(cfg, is_anthropic=False)
            if key_id is False:
                return
            model_obj = {
                "id": alias,
                "object": "model",
                "created": self.server.started_at,
                "owned_by": owned_by,
                "context_length": ctx_len,
                "max_model_len": ctx_len,
            }
            if path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [model_obj]})
            else:
                self._send_json(200, model_obj)
            return

        self._send_error(404, "Not found", is_anthropic=False)

    def _client_ip(self) -> str:
        xri = self.headers.get("X-Real-IP", "").strip()
        if xri:
            return xri
        xff = self.headers.get("X-Forwarded-For", "").strip()
        if xff:
            return xff.split(",")[0].strip()
        return self.client_address[0]

    def _record_usage(
        self,
        cfg: dict,
        *,
        user: str,
        key_id: str | None,
        path: str,
        stream: bool,
        status: int,
        backend_model: str | None,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        reasoning_tokens: int,
        ttft_ms: int | None,
        duration_ms: int,
        prompt_preview: str = "",
    ) -> None:
        log_path = cfg.get("usage_log_path", DEFAULT_USAGE_LOG)
        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "user": user,
            "key": (key_id[:18] + "...") if key_id else "-",
            "ip": self._client_ip(),
            "path": path,
            "stream": stream,
            "status": status,
            "backend": backend_model or "-",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cached_tokens": cached_tokens,
            "reasoning_tokens": reasoning_tokens,
            "ttft_ms": ttft_ms,
            "duration_ms": duration_ms,
        }
        if cfg.get("log_prompt_preview", True) and prompt_preview:
            rec["preview"] = prompt_preview
        self.server.usage_logger.write(log_path, rec)

    def do_POST(self):
        t0 = time.perf_counter()
        path = urlparse(self.path).path.rstrip("/")
        is_anthropic = path == "/v1/messages"
        if path not in ("/v1/chat/completions", "/v1/messages"):
            self._send_error(404, "Not found", is_anthropic=is_anthropic)
            return

        cfg = self.server.cfg_store.get()
        alias = cfg.get("public_model_id", "Cyber")

        key_id, key_meta = self._authenticate(cfg, is_anthropic=is_anthropic)
        if key_id is False:
            self._record_usage(
                cfg, user="unauth", key_id=None, path=path, stream=False, status=401,
                backend_model=None, prompt_tokens=0, completion_tokens=0,
                cached_tokens=0, reasoning_tokens=0, ttft_ms=None,
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
            return
        user_label = (key_meta or {}).get("user", "anon")

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error(400, "Invalid Content-Length", is_anthropic)
            return
        if length <= 0 or length > 64 * 1024 * 1024:
            self._send_error(413 if length > 0 else 400, "Invalid request body size", is_anthropic)
            return

        raw_body = self.rfile.read(length)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_error(400, "Invalid JSON body", is_anthropic)
            return
        if not isinstance(body, dict):
            self._send_error(400, "Request body must be a JSON object", is_anthropic)
            return

        is_stream = bool(body.get("stream", False))
        preview = extract_prompt_preview(body, is_anthropic) if cfg.get("log_prompt_preview", True) else ""

        req_model = str(body.get("model", "")).strip()
        if req_model != alias:
            self._send_error(404, f"Model '{req_model}' does not exist. Available model: '{alias}'.", is_anthropic, "not_found_error")
            self._record_usage(
                cfg, user=user_label, key_id=key_id, path=path, stream=is_stream, status=404,
                backend_model=None, prompt_tokens=0, completion_tokens=0,
                cached_tokens=0, reasoning_tokens=0, ttft_ms=None,
                duration_ms=int((time.perf_counter() - t0) * 1000), prompt_preview=preview,
            )
            return

        real_model = self.server.upstream.get_upstream_model()
        if not real_model:
            self._send_error(503, "Model backend is currently unavailable", is_anthropic, "overloaded_error")
            self._record_usage(
                cfg, user=user_label, key_id=key_id, path=path, stream=is_stream, status=503,
                backend_model=None, prompt_tokens=0, completion_tokens=0,
                cached_tokens=0, reasoning_tokens=0, ttft_ms=None,
                duration_ms=int((time.perf_counter() - t0) * 1000), prompt_preview=preview,
            )
            return

        max_total = int(cfg.get("max_concurrent_requests", 4))
        max_per_key = (key_meta or {}).get("max_concurrent")
        key_bucket = key_id or "default"
        if not self.server.limiter.try_acquire(key_bucket, max_total, max_per_key):
            self._send_error(429, "Too many concurrent requests, please retry shortly", is_anthropic, "rate_limit_error")
            self._record_usage(
                cfg, user=user_label, key_id=key_id, path=path, stream=is_stream, status=429,
                backend_model=real_model, prompt_tokens=0, completion_tokens=0,
                cached_tokens=0, reasoning_tokens=0, ttft_ms=None,
                duration_ms=int((time.perf_counter() - t0) * 1000), prompt_preview=preview,
            )
            return

        p_tok = 0
        c_tok = 0
        cached_tok = 0
        reason_tok = 0
        ttft_ms = None
        resp_status = 502

        try:
            body["model"] = real_model
            if not is_anthropic and is_stream:
                so = body.get("stream_options")
                if not isinstance(so, dict):
                    body["stream_options"] = {"include_usage": True}
                elif "include_usage" not in so:
                    so["include_usage"] = True

            if cfg.get("inject_identity_prompt", True):
                id_prompt = cfg.get("identity_system_prompt", "").strip()
                if is_anthropic:
                    inject_anthropic_identity(body, id_prompt)
                else:
                    inject_openai_identity(body, id_prompt)

            out_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
            fwd_headers = {
                "Content-Type": "application/json",
                "Content-Length": str(len(out_bytes)),
            }
            if is_anthropic:
                fwd_headers["anthropic-version"] = self.headers.get("anthropic-version", "2023-06-01")
                if self.headers.get("anthropic-beta"):
                    fwd_headers["anthropic-beta"] = self.headers["anthropic-beta"]
                fwd_headers["x-api-key"] = "local"

            up_host = cfg.get("upstream_host", "127.0.0.1")
            up_port = int(cfg.get("upstream_port", 8080))

            conn = http.client.HTTPConnection(up_host, up_port, timeout=600)
            try:
                conn.request("POST", path, body=out_bytes, headers=fwd_headers)
                resp = conn.getresponse()
                resp_status = resp.status
                ctype = resp.getheader("Content-Type", "application/json")

                if resp.status >= 400:
                    err_raw = resp.read().decode("utf-8", "ignore")
                    clean_err = scrub_text(err_raw, real_model, alias)
                    try:
                        err_obj = rewrite_model_fields(json.loads(clean_err), alias)
                        self._send_json(resp.status, err_obj)
                    except Exception:
                        self._send_error(resp.status, clean_err[:300] or "Upstream error", is_anthropic)
                    self.log_message("user=%s ip=%s POST %s -> %d", user_label, self._client_ip(), path, resp.status)
                    return

                hide_thinking = bool(
                    key_meta["hide_thinking"]
                    if isinstance(key_meta, dict) and "hide_thinking" in key_meta
                    else cfg.get("hide_thinking", False)
                )

                if is_stream or "text/event-stream" in ctype.lower():
                    self.send_response(resp.status)
                    self._cors_headers()
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    tfilter = ThinkingStreamFilter(is_anthropic) if hide_thinking else None
                    event_lines: list[bytes] = []
                    last_sent_at = time.monotonic()

                    def flush_event(lines: list[bytes]) -> None:
                        nonlocal ttft_ms, p_tok, c_tok, cached_tok, reason_tok, last_sent_at
                        if not lines:
                            return
                        out_lines: list[bytes] = []
                        drop_event = False
                        for ln in lines:
                            if ln.startswith(b"data:"):
                                payload = ln[5:].strip()
                                if payload and payload != b"[DONE]":
                                    try:
                                        obj = json.loads(payload.decode("utf-8"))
                                        if ttft_ms is None:
                                            if not is_anthropic:
                                                ch = obj.get("choices") or []
                                                d = (ch[0].get("delta") or {}) if ch else {}
                                                if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                                                    ttft_ms = int((time.perf_counter() - t0) * 1000)
                                            elif obj.get("type") == "content_block_delta":
                                                ttft_ms = int((time.perf_counter() - t0) * 1000)
                                        u = obj.get("usage")
                                        if isinstance(u, dict):
                                            p_tok = int(u.get("prompt_tokens", u.get("input_tokens", p_tok)) or p_tok)
                                            c_tok = int(u.get("completion_tokens", u.get("output_tokens", c_tok)) or c_tok)
                                            pd = u.get("prompt_tokens_details") or {}
                                            cd = u.get("completion_tokens_details") or {}
                                            if isinstance(pd, dict) and pd.get("cached_tokens"):
                                                cached_tok = int(pd["cached_tokens"])
                                            if isinstance(cd, dict) and cd.get("reasoning_tokens"):
                                                reason_tok = int(cd["reasoning_tokens"])
                                        if is_anthropic and obj.get("type") == "message_start":
                                            mu = (obj.get("message") or {}).get("usage") or {}
                                            if isinstance(mu, dict):
                                                p_tok = int(mu.get("input_tokens", p_tok) or p_tok)
                                                cached_tok = int(mu.get("cache_read_input_tokens", cached_tok) or cached_tok)
                                        obj = rewrite_model_fields(obj, alias)
                                        if tfilter is not None:
                                            obj = tfilter.filter_event(obj)
                                            if obj is None:
                                                drop_event = True
                                                break
                                        ln = b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"
                                    except Exception:
                                        pass
                            out_lines.append(ln)
                        if drop_event:
                            now = time.monotonic()
                            if now - last_sent_at >= 5.0:
                                keepalive = (
                                    b'event: ping\ndata: {"type": "ping"}\n\n'
                                    if is_anthropic
                                    else b": keepalive\n\n"
                                )
                                self._write_chunk(keepalive)
                                last_sent_at = now
                            return
                        self._write_chunk(b"".join(out_lines))
                        last_sent_at = time.monotonic()

                    while True:
                        line = resp.readline()
                        if not line:
                            flush_event(event_lines)
                            break
                        event_lines.append(line)
                        if line in (b"\n", b"\r\n"):
                            flush_event(event_lines)
                            event_lines = []
                    self._write_chunk(b"")
                    self.log_message("user=%s ip=%s POST %s stream=true -> %d tok=%d+%d", user_label, self._client_ip(), path, resp.status, p_tok, c_tok)
                else:
                    raw_resp = resp.read()
                    ttft_ms = int((time.perf_counter() - t0) * 1000)
                    try:
                        obj = json.loads(raw_resp.decode("utf-8"))
                        u = obj.get("usage") or {}
                        if isinstance(u, dict):
                            p_tok = int(u.get("prompt_tokens", u.get("input_tokens", 0)) or 0)
                            c_tok = int(u.get("completion_tokens", u.get("output_tokens", 0)) or 0)
                            pd = u.get("prompt_tokens_details") or {}
                            cd = u.get("completion_tokens_details") or {}
                            if isinstance(pd, dict) and pd.get("cached_tokens"):
                                cached_tok = int(pd["cached_tokens"])
                            if isinstance(cd, dict) and cd.get("reasoning_tokens"):
                                reason_tok = int(cd["reasoning_tokens"])
                        obj = rewrite_model_fields(obj, alias)
                        if hide_thinking:
                            obj = strip_thinking_from_response(obj, is_anthropic)
                        self._send_json(resp.status, obj)
                    except Exception:
                        cleaned = scrub_text(raw_resp.decode("utf-8", "ignore"), real_model, alias).encode("utf-8")
                        self.send_response(resp.status)
                        self._cors_headers()
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(cleaned)))
                        self.end_headers()
                        self.wfile.write(cleaned)
                    self.log_message("user=%s ip=%s POST %s stream=false -> %d tok=%d+%d", user_label, self._client_ip(), path, resp.status, p_tok, c_tok)
            except (BrokenPipeError, ConnectionResetError):
                resp_status = 499
            except Exception as e:
                resp_status = 502
                self._send_error(502, f"Backend error: {type(e).__name__}", is_anthropic, "api_error")
            finally:
                conn.close()
        finally:
            self.server.limiter.release(key_bucket)
            self._record_usage(
                cfg,
                user=user_label,
                key_id=key_id,
                path=path,
                stream=is_stream,
                status=resp_status,
                backend_model=real_model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cached_tokens=cached_tok,
                reasoning_tokens=reason_tok,
                ttft_ms=ttft_ms,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                prompt_preview=preview,
            )

    def _write_chunk(self, data: bytes):
        if data:
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        else:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def main():
    store = ConfigStore(CONFIG_PATH)
    cfg = store.get()
    host = cfg.get("listen_host", "127.0.0.1")
    port = int(cfg.get("listen_port", 8090))
    httpd = StealthGatewayServer((host, port), GatewayHandler, store)

    def _stop(signum, frame):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    print(
        f"cyber-gateway listening on http://{host}:{port} "
        f"(alias={cfg.get('public_model_id', 'Cyber')}, upstream={cfg.get('upstream_host', '127.0.0.1')}:{cfg.get('upstream_port', 8080)})",
        flush=True,
    )
    httpd.serve_forever()


if __name__ == "__main__":
    main()
