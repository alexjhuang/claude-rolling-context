#!/usr/bin/env python3
"""Amazon Bedrock path: SigV4, event-stream parsing, the live proxy against a
mock Bedrock, and the localhost guards.

    python tests/test_bedrock.py

Where botocore is installed it runs twice: once signing through botocore, once
with botocore blocked so the stdlib signer carries the live case. All
credentials and conversations here are synthetic.
"""
import base64
import datetime
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import http.client
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PROXY = os.path.join(HERE, "..", "proxy")
sys.path.insert(0, PROXY)

# AWS's documented example credentials, plus a made-up session token.
KEY = "AKIDEXAMPLE"
SECRET = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"
TOKEN = "FAKE-SESSION-TOKEN-for-tests-only"
REGION = "us-east-1"
MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
SUMMARY_MARKER = "[ROLLING_CONTEXT_SUMMARY]"
COMPACTION_MARKER = "housekeeping request from me"

_fails = 0


def check(label, cond, extra=""):
    global _fails
    if cond:
        print(f"  ok   {label}")
    else:
        _fails += 1
        print(f"  FAIL {label} {extra}")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ------------------------------------------------------------------ SigV4 ---

def sigv4_cases(bedrock):
    print("SigV4")
    # AWS SigV4 test suite, "get-vanilla".
    vec_now = datetime.datetime(2015, 8, 30, 12, 36, 0, tzinfo=datetime.timezone.utc)
    h = bedrock.sigv4("GET", "https://example.amazonaws.com/", b"", "us-east-1",
                      KEY, SECRET, now=vec_now, service="service")
    check("AWS published test vector get-vanilla", h["Authorization"] ==
          "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, "
          "SignedHeaders=host;x-amz-date, "
          "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
          h["Authorization"])

    if bedrock.botocore is None:
        print("  skip botocore cross-check (botocore not installed)")
        return
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import ReadOnlyCredentials

    now = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    rt = f"https://bedrock-runtime.{REGION}.amazonaws.com"
    cases = [
        ("POST", f"{rt}/model/{MODEL}/invoke-with-response-stream", b'{"a": 1}', None),
        ("POST", f"{rt}/model/{MODEL.replace(':', '%3A')}/invoke", b'{"a": 1}', TOKEN),
        ("GET", f"https://bedrock.{REGION}.amazonaws.com/inference-profiles"
                f"?type=SYSTEM_DEFINED&maxResults=5", b"", TOKEN),
        ("POST", "http://127.0.0.1:8123/model/x/count-tokens", b"{}", TOKEN),
    ]
    import botocore.auth
    if hasattr(botocore.auth, "get_current_datetime"):
        clock = mock.patch.object(botocore.auth, "get_current_datetime", return_value=now)
    else:  # older botocore reads datetime.datetime.utcnow()
        class Fixed(datetime.datetime):
            @classmethod
            def utcnow(cls):
                return now.replace(tzinfo=None)
        clock = mock.patch.object(botocore.auth.datetime, "datetime", Fixed)
    for method, url, body, token in cases:
        mine = bedrock.sigv4(method, url, body, REGION, KEY, SECRET, token, now=now)
        req = AWSRequest(method=method, url=url, data=body)
        with clock:
            SigV4Auth(ReadOnlyCredentials(KEY, SECRET, token), "bedrock", REGION).add_auth(req)
        same = (mine["Authorization"] == req.headers["Authorization"]
                and mine.get("X-Amz-Security-Token") == req.headers.get("X-Amz-Security-Token"))
        check(f"stdlib signature == botocore: {method} {url.split('.com')[-1][:60]}", same,
              f"\n    mine: {mine['Authorization']}\n    boto: {req.headers['Authorization']}")


# ----------------------------------------------------------- event stream ---

def frame(headers, payload):
    hb = b"".join(bytes([len(k)]) + k.encode() + b"\x07" + struct.pack(">H", len(v)) + v.encode()
                  for k, v in headers.items())
    prelude = struct.pack(">II", 16 + len(hb) + len(payload), len(hb))
    msg = prelude + struct.pack(">I", zlib.crc32(prelude)) + hb + payload
    return msg + struct.pack(">I", zlib.crc32(msg))


def chunk(event):
    data = base64.b64encode(json.dumps(event).encode()).decode()
    return frame({":event-type": "chunk", ":content-type": "application/json",
                  ":message-type": "event"}, json.dumps({"bytes": data, "p": "abcdef"}).encode())


def stream(reply, input_tokens, cache_read=0, cache_create=0):
    events = [
        {"type": "message_start", "message": {
            "id": "msg_x", "type": "message", "role": "assistant", "model": "m",
            "content": [], "stop_reason": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 1,
                      "cache_read_input_tokens": cache_read,
                      "cache_creation_input_tokens": cache_create}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": reply}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]
    return b"".join(chunk(e) for e in events)


def eventstream_cases(bedrock):
    print("event stream")
    buf = stream("hello", 1234, cache_read=1000, cache_create=200)
    exc = frame({":exception-type": "throttlingException", ":content-type": "application/json",
                 ":message-type": "exception"}, b'{"message":"slow down"}')
    frames = list(bedrock.iter_events(buf + exc))
    check("all frames decoded", len(frames) == 7, len(frames))
    check("headers decoded", frames[0][0].get(":event-type") == "chunk"
          and frames[-1][0].get(":exception-type") == "throttlingException")
    sse = bedrock.eventstream_to_sse(buf + exc)
    events = [json.loads(l[6:]) for l in sse.split("\n") if l.startswith("data: ")]
    check("chunk events become SSE data lines; exceptions skipped", len(events) == 6, len(events))
    usage = events[0]["message"]["usage"]
    check("usage readable from message_start",
          (usage["input_tokens"], usage["cache_read_input_tokens"],
           usage["cache_creation_input_tokens"]) == (1234, 1000, 200), usage)
    check("a truncated tail frame is ignored, not misparsed",
          len(list(bedrock.iter_events(buf[:-5]))) == 5)
    if bedrock.botocore is not None:
        from botocore.eventstream import EventStreamBuffer
        b = EventStreamBuffer()
        b.add_data(buf)
        check("fixture frames are valid event-stream (botocore parses, CRCs ok)",
              len(list(b)) == 6)


# ----------------------------------------------------------------- guards ---

def guard_cases(bedrock, home):
    print("localhost guards (unit)")
    ok_h = {"Host": "127.0.0.1:5588", "Content-Type": "application/json"}
    with mock.patch.dict(os.environ, {"HOME": home}):
        os.environ.pop("ANTHROPIC_BEDROCK_BASE_URL", None)
        r = bedrock.refusal("POST", ok_h, 5588)
        check("not opted in -> 404, nothing signed", r and r[0] == 404, r)
        os.environ["ANTHROPIC_BEDROCK_BASE_URL"] = "http://127.0.0.1:5588"
        check("opted in, Claude Code-shaped request -> allowed",
              bedrock.refusal("POST", ok_h, 5588) is None)
        check("localhost:<port> allowed", bedrock.refusal(
            "POST", dict(ok_h, Host="localhost:5588"), 5588) is None)
        check("base URL on another port is not an opt-in",
              (bedrock.refusal("POST", ok_h, 5599) or [0])[0] == 404)
        for label, h, method, want in [
            ("rebinding Host name", dict(ok_h, Host="evil.example:5588"), "POST", 403),
            ("Host without port", dict(ok_h, Host="127.0.0.1"), "POST", 403),
            ("Host on another port", dict(ok_h, Host="127.0.0.1:80"), "POST", 403),
            ("Origin header", dict(ok_h, Origin="https://evil.example"), "POST", 403),
            ("Origin: null", dict(ok_h, Origin="null"), "GET", 403),
            ("<img>-style GET with Sec-Fetch-Site", {"Host": "127.0.0.1:5588",
                                                     "Sec-Fetch-Site": "cross-site"}, "GET", 403),
            ("text/plain POST", dict(ok_h, **{"Content-Type": "text/plain"}), "POST", 415),
            ("form POST", dict(ok_h, **{"Content-Type": "application/x-www-form-urlencoded"}),
             "POST", 415),
        ]:
            r = bedrock.refusal(method, h, 5588)
            check(f"{label} -> {want}", r and r[0] == want, r)
        check("GET without a body needs no Content-Type",
              bedrock.refusal("GET", {"Host": "127.0.0.1:5588"}, 5588) is None)
    check("routes", bedrock.is_route("POST", f"/model/{MODEL}/count-tokens")
          and bedrock.is_route("GET", "/inference-profiles?type=SYSTEM_DEFINED")
          and not bedrock.is_route("GET", "/model/x/invoke")
          and not bedrock.is_route("POST", "/v1/messages")
          and not bedrock.is_route("DELETE", "/inference-profiles/x"))
    check("invoke model id parsed and unquoted",
          bedrock.invoke_model(f"/model/{MODEL.replace(':', '%3A')}/invoke") == MODEL
          and bedrock.invoke_model(f"/model/{MODEL}/invoke-with-response-stream") == MODEL
          and bedrock.invoke_model(f"/model/{MODEL}/count-tokens") is None)


# ------------------------------------------------------ live, mock Bedrock ---

class MockBedrock(BaseHTTPRequestHandler):
    """Checks every signature against the body that actually arrived."""
    protocol_version = "HTTP/1.1"
    seen = []
    input_tokens = 5000

    def log_message(self, *a):
        pass

    def _answer(self, status, ctype, body):
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return body

    def _handle(self):
        import bedrock
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        amz = self.headers.get("X-Amz-Date") or ""
        try:
            now = datetime.datetime.strptime(amz, "%Y%m%dT%H%M%SZ")
            want = bedrock.sigv4(self.command, f"http://{self.headers['Host']}{self.path}", body,
                                 REGION, KEY, SECRET, self.headers.get("X-Amz-Security-Token"),
                                 now=now)["Authorization"]
        except ValueError:
            want = None
        rec = {"method": self.command, "path": self.path, "body": body,
               "sig_ok": want is not None and self.headers.get("Authorization") == want,
               "token": self.headers.get("X-Amz-Security-Token")}
        MockBedrock.seen.append(rec)
        path = self.path.split("?")[0]
        if path.endswith("/invoke-with-response-stream"):
            rec["sent"] = self._answer(200, "application/vnd.amazon.eventstream",
                                       stream("ok", MockBedrock.input_tokens))
        elif path.endswith("/invoke"):
            last = json.dumps(json.loads(body)["messages"][-1])
            text = ("SUMMARY: the earlier turns, densely compacted."
                    if COMPACTION_MARKER in last else "ok")
            self._answer(200, "application/json", json.dumps({
                "id": "msg_y", "type": "message", "role": "assistant", "model": "m",
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 20}}).encode())
        elif path.endswith("/count-tokens"):
            self._answer(200, "application/json", b'{"inputTokens": 7}')
        elif path.startswith("/inference-profiles"):
            self._answer(200, "application/json", b'{"inferenceProfileSummaries": []}')
        else:
            self._answer(404, "application/json", b'{"message": "unknown"}')

    do_GET = do_POST = _handle


def conversation(n, last):
    msgs = []
    for i in range(n):
        msgs.append({"role": "user", "content": f"question {i}: " + "context " * 60})
        msgs.append({"role": "assistant", "content": f"answer {i}: " + "detail " * 60})
    msgs.append({"role": "user", "content": last})
    return msgs


def call(port, method, path, body=None, headers=None):
    h = {"Content-Type": "application/json", "X-Claude-Code-Session-Id": "test-session"}
    h.update(headers or {})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request(method, path, body=body, headers=h)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def bedrock_body(messages):
    return json.dumps({"anthropic_version": "bedrock-2023-05-31",
                       "anthropic_beta": ["claude-code-20250219"], "max_tokens": 1000,
                       "system": [{"type": "text", "text": "You are a test fixture."}],
                       "messages": messages}).encode()


def last_stream(index=-1):
    # Background compactions land in `seen` concurrently; pick chat turns only.
    return [r for r in MockBedrock.seen if r["path"].endswith("-with-response-stream")][index]


def wait_health(port, pred, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        try:
            status, data = call(port, "GET", "/health")
            if status == 200 and pred(json.loads(data)):
                return json.loads(data)
        except OSError:
            pass
        time.sleep(0.2)
    return None


def live_cases(root, no_botocore):
    print("live proxy against a mock Bedrock")
    mock_port, port, mitm = free_port(), free_port(), free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", mock_port), MockBedrock)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    home = os.path.join(root, "home")
    os.makedirs(os.path.join(home, ".claude"))
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ROLLING_CONTEXT_", "AWS_", "ANTHROPIC_", "CLAUDE_CODE_"))}
    nowhere = os.path.join(root, "no-such-file")
    env.update(HOME=home, USERPROFILE=home,
               ROLLING_CONTEXT_PORT=str(port), ROLLING_CONTEXT_MITM_PORT=str(mitm),
               ROLLING_CONTEXT_TRIGGER="1000", ROLLING_CONTEXT_TARGET="400",
               ROLLING_CONTEXT_LOG_LEVEL="DEBUG",
               ANTHROPIC_BEDROCK_BASE_URL=f"http://127.0.0.1:{port}",
               AWS_ENDPOINT_URL_BEDROCK_RUNTIME=f"http://127.0.0.1:{mock_port}",
               AWS_ENDPOINT_URL_BEDROCK=f"http://127.0.0.1:{mock_port}",
               AWS_REGION=REGION, AWS_ACCESS_KEY_ID=KEY, AWS_SECRET_ACCESS_KEY=SECRET,
               AWS_SESSION_TOKEN=TOKEN, AWS_EC2_METADATA_DISABLED="true",
               AWS_CONFIG_FILE=nowhere, AWS_SHARED_CREDENTIALS_FILE=nowhere)
    if no_botocore:
        blocker = os.path.join(root, "nobotocore", "botocore")
        os.makedirs(blocker)
        with open(os.path.join(blocker, "__init__.py"), "w") as f:
            f.write("raise ImportError('blocked by test_bedrock.py')\n")
        env["PYTHONPATH"] = os.path.dirname(blocker)
    out_path = os.path.join(root, "proxy.out")
    with open(out_path, "wb") as out:
        proxy = subprocess.Popen([sys.executable, "server.py"], cwd=PROXY, env=env,
                                 stdout=out, stderr=subprocess.STDOUT)
    try:
        health = wait_health(port, lambda h: True)
        check("proxy up, Bedrock routing on", bool(health) and health.get("bedrock_enabled"),
              health)
        stream_path = f"/model/{MODEL}/invoke-with-response-stream"

        turn1 = conversation(24, "turn one: do the thing")
        status, got = call(port, "POST", stream_path, bedrock_body(turn1))
        first = last_stream()
        check("turn 1 streamed back byte-for-byte", status == 200 and got == first.get("sent"),
              status)
        check("turn 1 forwarded with a valid signature over its body", first["sig_ok"])
        check("session token forwarded", first["token"] == TOKEN)

        health = wait_health(port, lambda h: h.get("compression_count", 0) >= 1)
        check("usage from the event stream triggered a compression", bool(health), health)
        time.sleep(0.5)

        summ = [r for r in MockBedrock.seen if r["path"].endswith("/invoke")]
        sb = json.loads(summ[0]["body"]) if summ else {}
        check("summarizer went to InvokeModel on the session's model",
              bool(summ) and summ[0]["path"] == f"/model/{MODEL.replace(':', '%3A')}/invoke")
        check("summarizer body is Bedrock-shaped (version and betas kept, no model/stream)",
              sb.get("anthropic_version") == "bedrock-2023-05-31"
              and sb.get("anthropic_beta") == ["claude-code-20250219"]
              and "model" not in sb and "stream" not in sb, sorted(sb))
        check("summarizer request signed", bool(summ) and summ[0]["sig_ok"])

        turn2 = turn1 + [{"role": "assistant", "content": "did the thing"},
                         {"role": "user", "content": "turn two: keep going"}]
        status, _ = call(port, "POST", stream_path, bedrock_body(turn2))
        second = last_stream()
        sent = json.loads(second["body"])
        local = len(json.dumps(turn2))
        upstream = len(json.dumps(sent["messages"]))
        check("turn 2 carries the rolling summary",
              status == 200 and SUMMARY_MARKER in json.dumps(sent["messages"][0]))
        check(f"turn 2 sent materially smaller ({upstream:,} vs {local:,} chars)",
              upstream < local * 0.75)
        check("turn 2 body stays Bedrock-shaped",
              sent.get("anthropic_version") == "bedrock-2023-05-31" and "model" not in sent
              and sent["messages"][-1]["content"] == "turn two: keep going")
        check("rewritten turn 2 signed over the rewritten body", second["sig_ok"])

        ct_body = b'{"input": {"invokeModel": {"body": "e30="}}}'
        status, data = call(port, "POST", f"/model/{MODEL}/count-tokens", ct_body)
        ct = [r for r in MockBedrock.seen if r["path"].endswith("/count-tokens")]
        check("count-tokens passed through signed and unmodified",
              status == 200 and data == b'{"inputTokens": 7}'
              and ct and ct[0]["body"] == ct_body and ct[0]["sig_ok"])
        status, data = call(port, "GET", "/inference-profiles?type=SYSTEM_DEFINED")
        cp = [r for r in MockBedrock.seen if r["path"].startswith("/inference-profiles")]
        check("control-plane GET passed through signed",
              status == 200 and cp and cp[0]["sig_ok"] and cp[0]["method"] == "GET"
              and cp[0]["path"] == "/inference-profiles?type=SYSTEM_DEFINED")

        # Turn 2 was over the trigger too, so a second compaction may still land.
        wait_health(port, lambda h: h.get("active_compressions") == 0)
        n = len(MockBedrock.seen)
        for label, path, headers, want in [
            ("rebinding Host", stream_path, {"Host": f"evil.example:{port}"}, 403),
            ("Origin header", stream_path, {"Origin": "https://evil.example"}, 403),
            ("text/plain body", stream_path, {"Content-Type": "text/plain"}, 415),
            ("Origin on count-tokens", f"/model/{MODEL}/count-tokens",
             {"Origin": "https://evil.example"}, 403),
            ("MITM-style Host api.anthropic.com", stream_path, {"Host": "api.anthropic.com"}, 403),
        ]:
            status, _ = call(port, "POST", path, bedrock_body(turn1), headers)
            check(f"live: {label} -> {want}", status == want, status)
        status, _ = call(port, "GET", "/inference-profiles", headers={
            "Origin": "https://evil.example"})
        check("live: Origin on control-plane GET -> 403", status == 403, status)
        check("refused requests never reached Bedrock", len(MockBedrock.seen) == n)

        # Claude Code sends http:// requests through HTTPS_PROXY in absolute
        # form; the MITM front-end relays those for the core port, nothing else.
        if "MITM front-end listening" in open(os.path.join(
                home, ".claude", "rolling-context-debug.log"), encoding="utf-8").read():
            ct_body = b'{"input": {"invokeModel": {"body": "e30="}}}'
            for target, want in [(port, 200), (mock_port, None)]:
                n = len(MockBedrock.seen)
                conn = http.client.HTTPConnection("127.0.0.1", mitm, timeout=10)
                try:
                    conn.request("POST", f"http://127.0.0.1:{target}/model/{MODEL}/count-tokens",
                                 body=ct_body, headers={"Content-Type": "application/json"})
                    status = conn.getresponse().status
                except (OSError, http.client.HTTPException):
                    status = None
                conn.close()
                label = ("core port relayed through the HTTPS_PROXY front-end" if want
                         else "other loopback ports are not relayed")
                check(label, status == want and (len(MockBedrock.seen) > n) == bool(want),
                      status)
        else:
            print("  skip MITM relay check (front-end not running: no cryptography?)")
    finally:
        proxy.terminate()
        try:
            proxy.wait(10)
        except subprocess.TimeoutExpired:
            proxy.kill()
        srv.shutdown()

    logs = ""
    for p in (out_path, os.path.join(home, ".claude", "rolling-context-debug.log")):
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                logs += f.read()
    check("DEBUG log written", "[MSG]" in logs)
    want = "stdlib" if no_botocore else "botocore"
    check(f"proxy signed via {want}", f"signing via {want}" in logs)
    for label, needle in [("secret key", SECRET), ("session token", TOKEN),
                          ("signature", "Signature="), ("Authorization value", "AWS4-HMAC-SHA256")]:
        check(f"DEBUG logs carry no {label}", needle not in logs)


def main():
    no_botocore = "--no-botocore" in sys.argv
    if no_botocore:
        sys.modules["botocore"] = None  # any `import botocore...` now raises ImportError
    root = tempfile.mkdtemp(prefix="rolling-context-bedrock-test-")
    home = os.path.join(root, "unit-home")
    os.makedirs(home)
    os.environ["HOME"] = home  # endpoints reads ~/.claude/settings.json
    try:
        import bedrock
        print(f"signing via {bedrock.signer()}\n")
        sigv4_cases(bedrock)
        eventstream_cases(bedrock)
        guard_cases(bedrock, home)
        live_cases(root, no_botocore)
        if bedrock.botocore is not None:
            print("\n== again with botocore blocked\n", flush=True)
            if subprocess.call([sys.executable, os.path.abspath(__file__), "--no-botocore"]):
                check("stdlib-signer run passed", False)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print()
    if _fails:
        print(f"FAILED ({_fails})")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
