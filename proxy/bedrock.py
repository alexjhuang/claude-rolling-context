"""Amazon Bedrock support: Claude Code -> this proxy -> Bedrock.

With ``ANTHROPIC_BEDROCK_BASE_URL=http://127.0.0.1:<port>`` and
``CLAUDE_CODE_SKIP_BEDROCK_AUTH=1``, Claude Code on Bedrock sends its Bedrock
requests here unsigned, in plain HTTP, so no TLS interception is needed. The
body of ``POST /model/{id}/invoke[-with-response-stream]`` is Anthropic
Messages JSON (``anthropic_version: "bedrock-2023-05-31"``, model in the path),
so server.py runs it through the same compressor and state machine as
``/v1/messages``. This module does the Bedrock-specific parts: which requests
are Bedrock's, the localhost guards, SigV4 signing (botocore when installed,
stdlib from env-var credentials otherwise), and reading token usage out of the
AWS event-stream response without changing a byte of it.

The proxy signs with the user's AWS credentials, so it only does so for users
who opted in (ANTHROPIC_BEDROCK_BASE_URL points at this port) and only for
requests that cannot have come from a browser page.
"""
import base64
import datetime
import hashlib
import hmac
import http.client
import json
import logging
import os
import struct
import threading
from urllib.parse import quote, unquote, urlsplit

import endpoints

try:
    import botocore.credentials
    import botocore.session
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    # botocore logs the canonical request (session token included) and the
    # signature at DEBUG; ROLLING_CONTEXT_LOG_LEVEL=DEBUG must not write them.
    logging.getLogger("botocore").setLevel(logging.WARNING)
except ImportError:  # optional: stdlib SigV4 from env-var credentials
    botocore = None

SERVICE = "bedrock"  # SigV4 signing name for both bedrock and bedrock-runtime
LOCAL_HOSTS = ("127.0.0.1", "localhost")
_SSL = endpoints.outbound_ssl_context()
# Client headers that must not reach Bedrock next to our own signature.
_AUTH_HEADERS = {"authorization", "x-api-key", "x-amz-date",
                 "x-amz-security-token", "x-amz-content-sha256"}


def _setting(name):
    return os.environ.get(name) or endpoints.settings_env().get(name) or ""


def enabled(port: int) -> bool:
    """True once the user pointed Claude Code's Bedrock base URL at this port.

    Read per request, from the environment and then settings.json, so adding
    the setting reaches an already-running proxy.
    """
    u = urlsplit(_setting("ANTHROPIC_BEDROCK_BASE_URL"))
    return u.hostname in LOCAL_HOSTS and u.port == port


def region() -> str:
    r = (os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
         or endpoints.settings_env().get("AWS_REGION"))
    if not r and botocore is not None:
        r = _session().get_config_variable("region")
    return r or "us-east-1"


def is_route(method: str, path: str) -> bool:
    """Bedrock runtime calls, plus the control-plane reads Claude Code makes."""
    if method == "POST":
        return path.startswith("/model/")
    if method == "GET":
        return path.startswith(("/inference-profiles", "/foundation-models"))
    return False


def invoke_model(path: str):
    """Model id of an InvokeModel call (the only ones worth compressing), else None."""
    parts = path.split("?", 1)[0].split("/")
    if len(parts) == 4 and parts[1] == "model" and parts[3] in (
            "invoke", "invoke-with-response-stream"):
        return unquote(parts[2])
    return None


def is_bedrock_body(body: dict) -> bool:
    return str(body.get("anthropic_version", "")).startswith("bedrock-")


def refusal(method: str, headers, port: int):
    """(status, reason) when this request must not be signed, else None.

    A web page can make the browser send requests to 127.0.0.1 (CSRF), or
    rebind its own hostname to it (DNS rebinding). Browsers send the page's
    Host name, an Origin header on POSTs and cross-origin requests, and
    Sec-Fetch-* headers on everything (even an <img> GET); they cannot send
    Content-Type: application/json cross-origin without a preflight, which
    carries an Origin too. Claude Code sends none of these.
    """
    if not enabled(port):
        return 404, (f"Bedrock routing is off on this proxy. Set "
                     f"ANTHROPIC_BEDROCK_BASE_URL=http://127.0.0.1:{port} and "
                     f"CLAUDE_CODE_SKIP_BEDROCK_AUTH=1 to route Claude Code's "
                     f"Bedrock traffic here.")
    if (headers.get("Host") or "").lower() not in (f"{h}:{port}" for h in LOCAL_HOSTS):
        return 403, "Host must be 127.0.0.1 or localhost on this port (DNS-rebinding guard)."
    if headers.get("Origin") is not None or any(
            k.lower().startswith("sec-fetch-") for k in headers.keys()):
        return 403, "Browser requests (Origin or Sec-Fetch-* headers) are refused (CSRF guard)."
    ctype = (headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
    if method == "POST" and ctype != "application/json":
        return 415, "Content-Type must be application/json."
    return None


# ---------------------------------------------------------------- signing ---

def sigv4(method, url, body, region, key, secret, token=None, now=None,
          service=SERVICE) -> dict:
    """SigV4 headers for one request, signing host and x-amz-* only.

    Canonicalization follows botocore (path re-quoted with safe "/~", query
    pairs sorted as sent), so the two produce identical signatures; the tests
    check that and an AWS published test vector.
    """
    u = urlsplit(url)
    amz_date = (now or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    host = u.hostname
    if u.port and u.port != {"http": 80, "https": 443}.get(u.scheme):
        host = f"{host}:{u.port}"
    signed = {"host": host, "x-amz-date": amz_date}
    if token:
        signed["x-amz-security-token"] = token
    names = sorted(signed)
    query = "&".join(f"{k}={v}" for k, v in sorted(
        p.partition("=")[::2] for p in u.query.split("&"))) if u.query else ""
    canonical = "\n".join([
        method, quote(u.path or "/", safe="/~"), query,
        "".join(f"{n}:{signed[n]}\n" for n in names), ";".join(names),
        hashlib.sha256(body or b"").hexdigest(),
    ])
    scope = f"{amz_date[:8]}/{region}/{service}/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope,
                         hashlib.sha256(canonical.encode()).hexdigest()])
    k = ("AWS4" + secret).encode()
    for part in (amz_date[:8], region, service, "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    out = {"X-Amz-Date": amz_date,
           "Authorization": (f"AWS4-HMAC-SHA256 Credential={key}/{scope}, "
                             f"SignedHeaders={';'.join(names)}, Signature={sig}")}
    if token:
        out["X-Amz-Security-Token"] = token
    return out


_creds_lock = threading.Lock()
_creds = None
_session_obj = None


def _session():
    global _session_obj
    with _creds_lock:
        if _session_obj is None:
            _session_obj = botocore.session.get_session()
        return _session_obj


def _credentials():
    """(access key, secret key, session token) from the standard AWS chain."""
    global _creds
    if botocore is None:
        key, secret = os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY")
        if not (key and secret):
            raise RuntimeError(
                "No AWS credentials for Bedrock: botocore is not installed, so only "
                "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (/ AWS_SESSION_TOKEN) are "
                "read. `pip install botocore` for profiles, SSO and instance roles.")
        return key, secret, os.environ.get("AWS_SESSION_TOKEN")
    session = _session()
    with _creds_lock:
        if _creds is None:
            _creds = session.get_credentials()
    if _creds is None:
        raise RuntimeError("No AWS credentials for Bedrock in the standard chain "
                           "(env, profile, SSO, container or instance role).")
    f = _creds.get_frozen_credentials()  # refreshes temporary credentials when due
    return f.access_key, f.secret_key, f.token


def sign(method, url, body, region) -> dict:
    key, secret, token = _credentials()
    if botocore is None:
        return sigv4(method, url, body, region, key, secret, token)
    req = AWSRequest(method=method, url=url, data=body or b"")
    SigV4Auth(botocore.credentials.ReadOnlyCredentials(key, secret, token),
              SERVICE, region).add_auth(req)
    return dict(req.headers.items())


def signer() -> str:
    return "botocore" if botocore is not None else "stdlib (env-var credentials)"


# ------------------------------------------------------------- forwarding ---

def base_url(path) -> str:
    """Upstream for this request; the standard AWS endpoint overrides apply."""
    r = region()
    if path.startswith("/model/"):
        return (os.environ.get("AWS_ENDPOINT_URL_BEDROCK_RUNTIME")
                or f"https://bedrock-runtime.{r}.amazonaws.com").rstrip("/")
    return (os.environ.get("AWS_ENDPOINT_URL_BEDROCK")
            or f"https://bedrock.{r}.amazonaws.com").rstrip("/")


def prepare(method, path, body, headers):
    """(connection, path, signed headers) to send one request to Bedrock."""
    base = base_url(path)
    out = {k: v for k, v in headers.items() if k.lower() not in _AUTH_HEADERS}
    out.update(sign(method, base + path, body, region()))
    u = urlsplit(base)
    if u.scheme == "https":
        conn = http.client.HTTPSConnection(u.hostname, u.port or 443, context=_SSL, timeout=600)
    else:
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
    return conn, path, out


def invoke(body: dict):
    """InvokeModel for the proxy's own summarization request -> (status, bytes).

    Non-streaming on purpose: the answer is one JSON message, which the
    compressor's parser already reads. The prompt cache keys on the prefix,
    not on streaming, so this still reads the session's cache.
    """
    body = dict(body)
    model = body.pop("model")
    body.pop("stream", None)
    raw = json.dumps(body).encode()
    path = f"/model/{quote(model, safe='')}/invoke"
    conn, path, headers = prepare("POST", path, raw, {
        "content-type": "application/json", "accept": "application/json"})
    try:
        conn.request("POST", path, body=raw, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


# ----------------------------------------------------------- event stream ---

_FIXED = {2: 1, 3: 2, 4: 4, 5: 8, 8: 8, 9: 16}  # header value type -> size


def iter_events(buf: bytes):
    """(headers, payload) for each complete AWS event-stream frame in buf.

    Frame: total_len u32, headers_len u32, prelude_crc u32, headers, payload,
    message_crc u32. CRCs are not checked: this only reads usage, the client
    still gets (and verifies) the original bytes.
    """
    i = 0
    while i + 16 <= len(buf):
        total, hlen = struct.unpack_from(">II", buf, i)
        if total < 16 or i + total > len(buf):
            break
        headers, j, end = {}, i + 12, i + 12 + hlen
        while j < end:
            n = buf[j]
            name = buf[j + 1:j + 1 + n].decode("utf-8", "replace")
            kind = buf[j + 1 + n]
            j += 2 + n
            if kind in (0, 1):
                value = kind == 0
            elif kind in (6, 7):
                (size,) = struct.unpack_from(">H", buf, j)
                value = buf[j + 2:j + 2 + size]
                if kind == 7:
                    value = value.decode("utf-8", "replace")
                j += 2 + size
            else:
                value = buf[j:j + _FIXED.get(kind, 0)]
                j += _FIXED.get(kind, 0)
            headers[name] = value
        yield headers, buf[end:i + total - 4]
        i += total


def eventstream_to_sse(buf: bytes) -> str:
    """Bedrock's stream as the SSE text server.py already parses for usage.

    Each chunk event carries {"bytes": base64(<Anthropic stream event JSON>)}.
    """
    lines = []
    for headers, payload in iter_events(buf):
        if headers.get(":message-type") != "event":
            continue
        try:
            event = json.loads(base64.b64decode(json.loads(payload)["bytes"]))
        except (ValueError, KeyError, TypeError):
            continue
        lines.append("data: " + json.dumps(event))
    return "\n".join(lines)
