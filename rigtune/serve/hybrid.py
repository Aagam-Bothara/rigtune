"""Hybrid spillover: keep the local engine inside the concurrency it was measured to serve within its limits, and
send the requests beyond it to a remote OpenAI-compatible API.

A request marked `X-Rigtune-Policy: local-only` is never sent there: it is served locally whatever the load, and
counted in the local load. A spilled request carries only what the remote API needs (its body, content type and
accepted types, and the remote key), never the client's own credentials, cookies or other headers.

API keys are read only from environment variables, never serialized into status snapshots, reprs, or
error messages, and URL userinfo/query parameters are scrubbed before exposure."""
from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, urlsplit, urlunsplit

# How long to wait for a connection to the remote API. Once connected, a request waits as long as a local one
# (no read timeout): a long answer or a reasoning model would otherwise fail and still be billed.
DEFAULT_SPILLOVER_CONNECT_TIMEOUT_S = 10.0

# The request header that pins a request to the local engine, and the value that does it.
PRIVACY_HEADER = "x-rigtune-policy"
LOCAL_ONLY = "local-only"
# The client headers a spilled request keeps; everything else (Authorization, cookies, the client's own headers for
# this proxy) stays here.
SPILLOVER_HEADERS = frozenset({"content-type", "accept"})


def refused_by_remote(status: int) -> bool:
    """Whether the remote API turned a spilled request down in a way the local engine can make up for: it would not
    take this request (400, 413, 422: a field or a size its model does not accept, such as a sampling temperature
    newer Claude models refuse, while the local engine takes the same body), it is rate limited (429), unavailable
    (5xx, 408), or misconfigured here (401, 403, 404: a wrong key, URL or model)."""
    return status in (400, 401, 403, 404, 408, 413, 422, 429) or status >= 500


# A request the remote would not take is that request's matter, not the remote's: it is served locally, nothing
# pauses (one client's malformed request must not stop the others spilling), and the log says so at most once a
# minute per path.
REQUEST_REJECTIONS = frozenset({400, 413, 422})
REJECTION_WARN_EVERY_S = 60.0

# Where an error message may start echoing the request back (pydantic's `input_value=...`, a JSON `input` field, or
# any quoted structure): the log keeps what comes before. A best effort: a server can quote a request in prose.
_ECHO_MARKERS = ("input_value=", "'input':", '"input":', "{", "[")


def error_hint(content: bytes, target: Optional["SpilloverTarget"] = None, limit: int = 160) -> str:
    """One line from a JSON error reply, for the log: its message (`error.message` in OpenAI and Anthropic style,
    a string `message` or `detail`) or else `error.type`. It is cut where the server may start echoing the request
    back (_ECHO_MARKERS), then the remote key and URL secrets are taken out, before it is shortened. A best effort: a
    server can still quote a request in prose. A reply that is not JSON (an HTML error page, say) gives no hint: its
    text is not parsed, so it cannot be scrubbed reliably."""
    try:
        body = json.loads(content)
    except (ValueError, UnicodeDecodeError):
        return ""
    if not isinstance(body, dict):
        return ""
    err = body.get("error")
    text = ""
    for candidate in ((err.get("message") if isinstance(err, dict) else err), body.get("message"),
                      body.get("detail")):
        if isinstance(candidate, str) and candidate.strip():
            text = candidate
            break
    if not text and isinstance(err, dict) and isinstance(err.get("type"), str):
        text = err["type"]
    cut = min((at for at in (text.find(m) for m in _ECHO_MARKERS) if at != -1), default=-1)
    if cut != -1:
        text = text[:cut].rstrip(" ,:;=([{") + " (the rest left out)"
    text = " ".join(scrub_secret(text, target).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


# How long spilling pauses after the remote refuses a request: a wrong key, URL or model (401, 403, 404) will not
# mend itself soon; a 429 says how long in Retry-After (within these bounds); anything else (an outage) is retried
# soon. A request the remote would not take (REQUEST_REJECTIONS) pauses nothing.
PAUSE_MISCONFIGURED_S = 60.0
PAUSE_DEFAULT_S = 5.0
PAUSE_MAX_S = 300.0


def refusal_pause_s(status: Optional[int], retry_after: Optional[str] = None) -> float:
    """Seconds to stop spilling after a refusal (status None: the remote could not be reached)."""
    if status in (401, 403, 404):
        return PAUSE_MISCONFIGURED_S
    if status == 429 and retry_after:
        try:
            seconds = float(retry_after.strip())
        except ValueError:
            return PAUSE_DEFAULT_S  # an HTTP date: the default is close enough
        if math.isfinite(seconds):
            return min(max(seconds, 1.0), PAUSE_MAX_S)
    return PAUSE_DEFAULT_S


def wants_local_only(headers: Mapping[str, str]) -> bool:
    """Whether the request asks never to leave this machine (`X-Rigtune-Policy: local-only`)."""
    return any(k.lower() == PRIVACY_HEADER and v.strip().lower() == LOCAL_ONLY for k, v in headers.items())


def spillover_headers(client_headers: Mapping[str, str], target: "SpilloverTarget") -> Dict[str, str]:
    """The headers a spilled request is sent with: SPILLOVER_HEADERS from the client, and the target's own key."""
    out = {k: v for k, v in client_headers.items() if k.lower() in SPILLOVER_HEADERS}
    if target.api_key:
        out["Authorization"] = f"Bearer {target.api_key}"
    return out


def _validate_http_url(url: str) -> str:
    """Validate an http/https URL with a hostname and strip trailing slashes from its path."""
    raw = url.strip()
    if not raw:
        raise ValueError("spillover URL must not be empty")
    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"spillover URL must use http:// or https:// (got {parsed.scheme!r})")
    if not parsed.hostname:
        raise ValueError("spillover URL must include a hostname")
    try:
        _ = parsed.port  # validates numeric port in 0..65535
    except ValueError as exc:
        raise ValueError(f"spillover URL has an invalid port: {exc}") from exc
    clean_path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme, parsed.netloc, clean_path, parsed.query, parsed.fragment))


# Fields a spilled-body edit may not touch: the model is set by URL@MODEL, the prompt is the request, and the proxy
# relies on `stream` and `stream_options` (for the usage it accounts) being as the client and the proxy set them.
PROTECTED_FIELDS = frozenset({"model", "messages", "prompt", "input", "stream", "stream_options"})
_FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _json_value(text: str) -> Any:
    """A set value: strict JSON (no NaN or Infinity, which a remote cannot parse)."""
    return json.loads(text, parse_constant=_no_constant)


def parse_body_edits(omit: Optional[str], set_fields: Optional[Sequence[str]]) -> Tuple[Tuple[str, ...],
                                                                                      Tuple[Tuple[str, str], ...]]:
    """`--spillover-omit` (comma-separated names) and `--spillover-set` (each FIELD=JSON) as checked edits;
    ValueError names the option, and never repeats a value."""
    omit_fields = tuple(name.strip() for name in (omit or "").split(",") if name.strip())
    if omit is not None and not omit_fields:
        raise ValueError("--spillover-omit needs at least one field name")
    pairs = []
    for item in set_fields or ():
        name, sep, value = item.partition("=")
        if not sep or not name.strip():
            raise ValueError("--spillover-set expects FIELD=JSON (an item has no '=', or no field name before "
                             "it)")
        pairs.append((name.strip(), value.strip()))
    _check_body_edits(omit_fields, tuple(pairs))
    return omit_fields, tuple(pairs)


def _check_body_edits(omit: Tuple[str, ...], set_pairs: Tuple[Tuple[str, str], ...]) -> None:
    """Refuse an edit of a protected or malformed field, a value that is not JSON, or a field both left out and
    set."""
    names = list(omit) + [name for name, _ in set_pairs]
    for name in names:
        if not isinstance(name, str) or not _FIELD_NAME.fullmatch(name):
            raise ValueError(f"spilled-request edits: {name!r} is not a request field name (letters, digits "
                             "and _)")
        if name in PROTECTED_FIELDS:
            raise ValueError(f"spilled-request edits: {name!r} cannot be edited ("
                             + ("the remote's model name goes in URL@MODEL" if name == "model" else
                                "the proxy and the request depend on it") + ")")
    for name, text in set_pairs:
        try:
            _json_value(text)
        except ValueError as exc:
            raise ValueError(f"--spillover-set: the value for {name!r} is not JSON ({exc})") from None
    both = set(omit) & {name for name, _ in set_pairs}
    if both:
        raise ValueError(f"spilled-request edits: {', '.join(sorted(both))} cannot be both left out and set")
    if len(set(names)) != len(names):
        raise ValueError("spilled-request edits: each field can be edited once")


@dataclass(frozen=True)
class SpilloverTarget:
    """Remote OpenAI-compatible API endpoint used when local concurrency slots are full."""

    base_url: str
    model_name: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
    input_price_per_1m: Optional[float] = None
    output_price_per_1m: Optional[float] = None
    connect_timeout_s: float = DEFAULT_SPILLOVER_CONNECT_TIMEOUT_S
    # Edits to a spilled request's top-level JSON fields, for a remote that refuses what the local engine takes: the
    # fields left out, and (field, JSON text) pairs set. The local engine always gets the request as it came.
    omit_fields: Tuple[str, ...] = ()
    set_fields: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _check_body_edits(self.omit_fields, self.set_fields)
        normalized = _validate_http_url(self.base_url)
        object.__setattr__(self, "base_url", normalized)
        parsed = urlsplit(normalized)
        if self.api_key and (parsed.username or parsed.password):
            raise ValueError("give the remote API's credentials one way: in the URL or in the key variable, not both")
        if self.model_name is not None:
            stripped = self.model_name.strip()
            if not stripped:
                raise ValueError("spillover model_name must not be empty when set")
            object.__setattr__(self, "model_name", stripped)
        for name in ("input_price_per_1m", "output_price_per_1m"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a finite number >= 0")
        if not math.isfinite(self.connect_timeout_s) or self.connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be a finite number of seconds > 0")

    def __repr__(self) -> str:
        return (
            f"SpilloverTarget(base_url={self.safe_url!r}, model_name={self.model_name!r}, "
            f"input_price_per_1m={self.input_price_per_1m!r}, "
            f"output_price_per_1m={self.output_price_per_1m!r}, "
            f"connect_timeout_s={self.connect_timeout_s!r}, omit_fields={self.omit_fields!r}, "
            f"set_fields={tuple(name for name, _ in self.set_fields)!r})"
        )

    @property
    def origin(self) -> str:
        """Scheme, credentials if the URL has them, host and port: what the HTTP client is built on. The URL's path
        is added once, by endpoint_path, and its query by query_params."""
        parsed = urlsplit(self.base_url)
        return urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))

    @property
    def query_params(self) -> List[Tuple[str, str]]:
        """The URL's own query (an Azure-style `?api-version=...`), sent with every spilled request in place of the
        client's."""
        return parse_qsl(urlsplit(self.base_url).query, keep_blank_values=True)

    @property
    def safe_url(self) -> str:
        """URL with any userinfo, query string, and fragment stripped for safe display/logging."""
        parsed = urlsplit(self.base_url)
        host = parsed.hostname or ""
        host_part = f"[{host}]" if ":" in host else host
        netloc = f"{host_part}:{parsed.port}" if parsed.port is not None else host_part
        return urlunsplit((parsed.scheme, netloc, parsed.path.rstrip("/"), "", ""))

    def endpoint_path(self, norm_v1_path: str) -> str:
        """Build the upstream request path for a normalized `/v1/{norm_v1_path}` suffix."""
        prefix = urlsplit(self.base_url).path.rstrip("/")
        suffix = norm_v1_path.lstrip("/")
        if prefix == "/v1" or prefix.endswith("/v1"):
            return f"{prefix}/{suffix}" if suffix else prefix
        return f"{prefix}/v1/{suffix}" if suffix else f"{prefix}/v1"


def _inspect_hostport(candidate: str) -> Tuple[bool, bool, bool]:
    """Inspect a candidate authority without userinfo.

    Returns `(is_valid_hostport, is_strong_host, is_explicit_host)` where:
    - `is_valid_hostport`: syntactically valid `host[:port]` (fails on `user:pass`).
    - `is_strong_host`: IP literal, localhost, dotted hostname, or host with explicit `:port`.
    - `is_explicit_host`: IP literal, localhost, or dotted hostname (strong even without `:port`).
    """
    if not candidate or any(ch in candidate for ch in ("@", "/", "?", "#", " ", "\t")):
        return False, False, False
    try:
        parsed = urlsplit(f"http://{candidate}")
        port = parsed.port
    except ValueError:
        return False, False, False
    host = parsed.hostname
    if not host or parsed.username is not None or parsed.password is not None:
        return False, False, False
    is_ip = False
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        pass
    is_explicit = is_ip or host.lower() == "localhost" or ("." in host and all(host.split(".")))
    is_strong = is_explicit or port is not None
    return True, is_strong, is_explicit


def _split_url_and_model(raw: str) -> Tuple[str, Optional[str]]:
    """Split `URL` or `URL@MODEL` without misinterpreting `http://user[:pass]@host`."""
    text = raw.strip()
    scheme, sep, rest = text.partition("://")
    if not sep or scheme.lower() not in ("http", "https") or not rest:
        raise ValueError("spillover target must be an http:// or https:// URL (optionally followed by @MODEL)")

    delim_idx = len(rest)
    for ch in ("/", "?", "#"):
        idx = rest.find(ch)
        if idx != -1 and idx < delim_idx:
            delim_idx = idx

    head = rest[:delim_idx]
    tail = rest[delim_idx:]

    # Any `@` after the authority section (`/`, `?`, `#`) cannot be userinfo, so it introduces `@MODEL`.
    if "@" in tail:
        path_part, model = tail.split("@", 1)
        if not model.strip():
            raise ValueError("spillover model name after '@' must not be empty")
        return f"{scheme}://{head}{path_part}", model.strip()

    if "@" not in head:
        return text, None

    # Two or more `@` in the authority head: first is userinfo, second starts `@MODEL`.
    if head.count("@") >= 2:
        first_at = head.find("@")
        second_at = head.find("@", first_at + 1)
        url_part = f"{scheme}://{head[:second_at]}"
        model = f"{head[second_at + 1:]}{tail}"
        if not model.strip():
            raise ValueError("spillover model name after '@' must not be empty")
        return url_part, model.strip()

    # Single `@` in the authority head: disambiguate `userinfo@host` vs `host[:port]@MODEL`.
    before_at, after_at_head = head.split("@", 1)
    after_full = f"{after_at_head}{tail}"

    valid_before, strong_before, explicit_before = _inspect_hostport(before_at)
    if not valid_before or not strong_before:
        return text, None

    _, strong_after, _ = _inspect_hostport(after_at_head)
    if not explicit_before and strong_after:
        return text, None

    if not after_full.strip():
        raise ValueError("spillover model name after '@' must not be empty")
    return f"{scheme}://{before_at}", after_full.strip()


def _parse_price(price: str) -> Tuple[float, float]:
    """Parse `INPUT,OUTPUT` per-1M token USD prices (both finite and >= 0)."""
    parts = [p.strip() for p in price.split(",")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError("spillover price must be 'INPUT,OUTPUT' USD per 1M tokens (e.g. '0.50,1.50')")
    try:
        inp, out = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ValueError(f"spillover price must contain numeric floats: {price!r}") from exc
    if not (math.isfinite(inp) and math.isfinite(out)) or inp < 0 or out < 0:
        raise ValueError("spillover input and output prices must be finite numbers >= 0")
    return inp, out


def parse_spillover(
    raw: str,
    key_env: Optional[str] = None,
    price: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
    omit: Optional[str] = None,
    set_fields: Optional[Sequence[str]] = None,
) -> SpilloverTarget:
    """Parse a spillover target specification (`URL` or `URL@MODEL`), optional API key env var, prices, and the
    edits made to spilled requests: `omit`, comma-separated field names, and `set_fields`, each `FIELD=JSON`."""
    url_part, model_name = _split_url_and_model(raw)

    api_key: Optional[str] = None
    if key_env is not None:
        env_name = key_env.strip()
        if not env_name:
            raise ValueError("spillover API key environment variable name must not be empty")
        env = os.environ if environ is None else environ
        val = env.get(env_name, "").strip()
        if not val:
            raise ValueError(f"spillover API key environment variable {env_name!r} is unset or empty")
        api_key = val

    input_price: Optional[float] = None
    output_price: Optional[float] = None
    if price is not None:
        input_price, output_price = _parse_price(price)

    omit_fields, pairs = parse_body_edits(omit, set_fields)

    return SpilloverTarget(
        base_url=url_part,
        model_name=model_name,
        api_key=api_key,
        input_price_per_1m=input_price,
        output_price_per_1m=output_price,
        omit_fields=omit_fields,
        set_fields=pairs,
    )


def spill_body(raw: bytes, target: SpilloverTarget) -> bytes:
    """The body a spilled request is sent with: the client's, with the remote's model name (URL@MODEL) and the
    target's field edits. A body that is not a JSON object is sent as it came."""
    if not target.omit_fields and not target.set_fields:
        return rewrite_model_in_body(raw, target.model_name)
    try:
        body = json.loads(raw) if raw else None
    except (ValueError, UnicodeDecodeError):
        return raw
    if not isinstance(body, dict):
        return raw
    if target.model_name:
        body["model"] = target.model_name
    for name in target.omit_fields:
        body.pop(name, None)
    for name, text in target.set_fields:
        body[name] = _json_value(text)
    return json.dumps(body).encode("utf-8")


def rewrite_model_in_body(raw: bytes, model_name: Optional[str]) -> bytes:
    """Rewrite the top-level `"model"` field in a JSON request body when `model_name` is set."""
    if not model_name or not raw:
        return raw
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return raw
    if not isinstance(body, dict):
        return raw
    body["model"] = model_name
    try:
        return json.dumps(body).encode("utf-8")
    except (TypeError, ValueError):
        return raw


def extract_usage_tokens(content: bytes, media_type: str = "") -> Tuple[int, int]:
    """Extract `(input_tokens, output_tokens)` from a JSON response carrying a `usage` object."""
    if not content or (media_type and "json" not in media_type.lower()):
        return 0, 0
    try:
        body = json.loads(content)
    except (ValueError, UnicodeDecodeError):
        return 0, 0
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return 0, 0

    def _pick(*keys: str) -> int:
        for key in keys:
            val = usage.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        return 0

    return _pick("prompt_tokens", "input_tokens"), _pick("completion_tokens", "output_tokens")


def scrub_secret(text: str, target: Optional[SpilloverTarget]) -> str:
    """Remove spillover API keys, URL credentials, and query strings from error text: the key whole, or any run
    that begins with its first 12 characters (a remote that masks the rest itself), the URL's password, and its
    query string whole or any one of its values."""
    if target is None or not text:
        return text
    cleaned = text
    if target.api_key:
        cleaned = cleaned.replace(target.api_key, "[REDACTED]")
        if len(target.api_key) >= 16:
            cleaned = re.sub(re.escape(target.api_key[:12]) + r"\S*", "[REDACTED]", cleaned)
    if target.base_url != target.safe_url:
        cleaned = cleaned.replace(target.base_url, target.safe_url)
        parsed = urlsplit(target.base_url)
        if parsed.password:
            cleaned = cleaned.replace(parsed.password, "[REDACTED]")
        if parsed.query:
            cleaned = cleaned.replace(parsed.query, "[REDACTED]")
            for _, value in parse_qsl(parsed.query):
                if len(value) >= 4:
                    cleaned = cleaned.replace(value, "[REDACTED]")
    return cleaned


class HybridTracker:
    """Concurrency slot tracker and request/token/cost accounting for hybrid local + spillover serving."""

    def __init__(
        self,
        max_local_in_flight: int,
        gpu_hourly_usd: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_local_in_flight < 1:
            raise ValueError("max_local_in_flight must be at least 1")
        if gpu_hourly_usd is not None and (not math.isfinite(gpu_hourly_usd) or gpu_hourly_usd < 0):
            raise ValueError("gpu_hourly_usd must be a finite number >= 0")
        self._clock = clock
        self._lock = threading.Lock()
        self.started_at: float = clock()
        self.max_local_in_flight: int = int(max_local_in_flight)
        self.local_in_flight: int = 0
        self.pinned_requests: int = 0
        self.fallback_requests: int = 0
        self.refusals: int = 0
        self.paused_until: float = 0.0
        self.paused_paths: Dict[str, float] = {}  # a 404 says the remote lacks that path, not the others
        self.rejections: int = 0
        self._rejection_warned: Dict[str, float] = {}  # path -> when its last rejection was logged
        self.local_requests: int = 0
        self.spilled_requests: int = 0
        self.local_errors: int = 0
        self.spilled_errors: int = 0
        self.local_input_tokens: int = 0
        self.local_output_tokens: int = 0
        self.spilled_input_tokens: int = 0
        self.spilled_output_tokens: int = 0
        self.gpu_hourly_usd: Optional[float] = gpu_hourly_usd

    def try_acquire_local(self, limit: Optional[int] = None) -> bool:
        """Non-blocking slot acquisition for local serving, under `limit` if given (else max_local_in_flight).
        Returns True if a slot was acquired."""
        with self._lock:
            if self.local_in_flight < (self.max_local_in_flight if limit is None else limit):
                self.local_in_flight += 1
                return True
            return False

    def acquire_local_pinned(self) -> None:
        """A local slot for a request that must stay local: taken even past the limit, so the load it adds is seen
        by the requests after it."""
        with self._lock:
            self.local_in_flight += 1
            self.pinned_requests += 1

    def acquire_local_fallback(self) -> None:
        """A local slot, past the limit, for a request that would have spilled: the remote refused it before any
        reply, or spilling is paused after a refusal."""
        with self._lock:
            self.local_in_flight += 1
            self.fallback_requests += 1

    def refused(self, pause_s: float, path: Optional[str] = None) -> bool:
        """The remote refused a spilled request: pause spilling for `pause_s` (never shortening a pause already
        running), for every request, or only for `path`'s (after a 404). True when this starts a pause, so the caller
        says so once, not once per request."""
        with self._lock:
            now = self._clock()
            until = self.paused_until if path is None else self.paused_paths.get(path, 0.0)
            starts = now >= until
            if path is None:
                self.paused_until = max(until, now + pause_s)
            else:
                self.paused_paths[path] = max(until, now + pause_s)
            self.refusals += 1
            return starts

    def rejected(self, path: str) -> bool:
        """The remote would not take one spilled request (REQUEST_REJECTIONS): counted, nothing paused. True when
        its warning is due: the first for `path`, then at most one a minute."""
        with self._lock:
            self.rejections += 1
            now = self._clock()
            last = self._rejection_warned.get(path)
            if last is not None and now - last < REJECTION_WARN_EVERY_S:
                return False
            self._rejection_warned[path] = now
            return True

    def spilling_paused(self, path: Optional[str] = None) -> bool:
        """Whether a request (to `path`) is kept local after a refusal."""
        with self._lock:
            now = self._clock()
            return now < self.paused_until or (path is not None and now < self.paused_paths.get(path, 0.0))

    def release_local(self) -> None:
        """Release a previously acquired local serving slot."""
        with self._lock:
            self.local_in_flight = max(0, self.local_in_flight - 1)

    def record(self, route: str, ok: bool, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Record completion of a routed inference request and its token usage."""
        inp = max(0, int(input_tokens))
        out = max(0, int(output_tokens))
        with self._lock:
            if route == "local":
                self.local_requests += 1
                if not ok:
                    self.local_errors += 1
                self.local_input_tokens += inp
                self.local_output_tokens += out
            elif route == "spillover":
                self.spilled_requests += 1
                if not ok:
                    self.spilled_errors += 1
                self.spilled_input_tokens += inp
                self.spilled_output_tokens += out
            else:
                raise ValueError(f"unknown hybrid route: {route!r}")

    def snapshot(self, target: SpilloverTarget) -> Dict[str, Any]:
        """Return a JSON-safe status and blended-cost report (never contains secrets)."""
        with self._lock:
            local_in_flight = self.local_in_flight
            pinned_requests = self.pinned_requests
            fallback_requests = self.fallback_requests
            refusals = self.refusals
            rejections = self.rejections
            now = self._clock()
            paused_s = max(0.0, self.paused_until - now)
            paused_paths = {p: round(u - now, 1) for p, u in self.paused_paths.items() if u > now}
            local_requests = self.local_requests
            spilled_requests = self.spilled_requests
            local_errors = self.local_errors
            spilled_errors = self.spilled_errors
            local_in = self.local_input_tokens
            local_out = self.local_output_tokens
            spilled_in = self.spilled_input_tokens
            spilled_out = self.spilled_output_tokens
            elapsed_s = max(0.0, self._clock() - self.started_at)

        total_requests = local_requests + spilled_requests
        spill_rate_pct = round((spilled_requests / total_requests) * 100.0, 2) if total_requests > 0 else 0.0

        local_gpu_usd: Optional[float] = None
        if self.gpu_hourly_usd is not None:
            local_gpu_usd = (elapsed_s / 3600.0) * self.gpu_hourly_usd

        spilled_api_usd: Optional[float] = None
        if target.input_price_per_1m is not None or target.output_price_per_1m is not None:
            spilled_api_usd = (
                (spilled_in / 1_000_000.0) * (target.input_price_per_1m or 0.0)
                + (spilled_out / 1_000_000.0) * (target.output_price_per_1m or 0.0)
            )

        total_usd: Optional[float] = None
        if local_gpu_usd is not None or spilled_api_usd is not None:
            total_usd = (local_gpu_usd or 0.0) + (spilled_api_usd or 0.0)

        total_output = local_out + spilled_out
        blended_per_1m_output: Optional[float] = None
        if total_usd is not None and total_output > 0:
            blended_per_1m_output = total_usd * 1_000_000.0 / total_output

        return {
            "enabled": True,
            "target_url": target.safe_url,
            "target_model": target.model_name,
            "spilled_fields_left_out": list(target.omit_fields),
            "spilled_fields_set": [name for name, _ in target.set_fields],
            "max_local_in_flight": self.max_local_in_flight,
            "local_in_flight": local_in_flight,
            "local_requests": local_requests,
            "local_only_requests": pinned_requests,
            "spillover_refusals": refusals,
            "spillover_rejected_requests": rejections,
            "served_locally_instead_of_spilling": fallback_requests,
            "spillover_paused_for_s": round(paused_s, 1),
            "spillover_paused_paths": paused_paths,
            "spilled_requests": spilled_requests,
            "spill_rate_pct": spill_rate_pct,
            "local_errors": local_errors,
            "spilled_errors": spilled_errors,
            "tokens": {
                "local_input": local_in,
                "local_output": local_out,
                "spilled_input": spilled_in,
                "spilled_output": spilled_out,
            },
            "cost_usd": {
                "local_gpu_usd": local_gpu_usd,
                "local_gpus_hourly_usd": self.gpu_hourly_usd,
                "spilled_api_usd": spilled_api_usd,
                "total_usd": total_usd,
                "blended_per_1m_output_tokens": blended_per_1m_output,
            },
        }
