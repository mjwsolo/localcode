"""Resumable HTTP ranges. Only fsynced, checksummed chunks are checkpointed."""
from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK_BYTES = 8 * 1024 * 1024
# The manifest grows with the file; rewriting and fsyncing it after every chunk is
# quadratic on a large model. Chunks are fsynced as they land, so at most this long
# of verified progress is re-fetched after a crash; a clean stop writes it at once.
CHECKPOINT_SECONDS = 5.0
# A chunk that fails (a dropped connection, a 5xx, one answer without the range, a CDN node
# with another ETag) is fetched again this many times in all, after these pauses, before the
# download stops. Verified chunks are kept either way.
CHUNK_ATTEMPTS = 5
CHUNK_BACKOFF_SECONDS = (0.5, 1.0, 2.0, 4.0)
# Hugging Face answers 429 (Too Many Requests) when it limits downloads, usually with a
# Retry-After header. Each wait honours it within these bounds, a few times, then the
# download stops with a message that says what happened.
RATE_LIMIT_ATTEMPTS = 6
RATE_LIMIT_MIN_WAIT = 1.0
RATE_LIMIT_MAX_WAIT = 60.0


# Each retry runs on the same downloader thread. Keep only its most recent
# complete checkpoint in memory. Restarts and changed files still get a full hash pass.
_recent = threading.local()


def _signature(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class RangeUnsupported(OSError):
    pass


class RateLimited(OSError):
    """HTTP 429 from the server: it asked us to slow down."""

    def __init__(self, retry_after: float | None = None):
        super().__init__("HTTP 429 Too Many Requests")
        self.retry_after = retry_after


def retry_after_seconds(value, attempt: int = 1) -> float:
    """Seconds to wait before retrying a 429: the Retry-After header (seconds or an HTTP
    date) when present, else a doubling pause; always within the RATE_LIMIT bounds."""
    wait = None
    if value not in (None, ""):
        try:
            wait = float(value)
        except (TypeError, ValueError):
            try:
                from email.utils import parsedate_to_datetime
                wait = parsedate_to_datetime(str(value)).timestamp() - time.time()
            except (TypeError, ValueError, IndexError, OverflowError):
                wait = None
    if wait is None:
        wait = 2.0 ** max(attempt, 1)
    return max(RATE_LIMIT_MIN_WAIT, min(wait, RATE_LIMIT_MAX_WAIT))


class _Stopped(Exception):
    """Another worker failed or the download was cancelled: leave this chunk."""


class _Expired(OSError):
    """The resolved (signed CDN) URL moved or was refused: resolve it again and retry."""

    def __init__(self, message: str, refused: str | None = None):
        super().__init__(message)
        self.refused = refused   # the URL that was refused, or None when a redirect was followed


def download(url: str, dest: Path, *, workers=16, progress=None, cancel=None, expected_size=None):
    from .bootstrap import DownloadCancelled
    import fcntl
    import certifi
    ctx = ssl.create_default_context()   # with the system's certificates (localcode.system_trust)
    ctx.load_verify_locations(certifi.where())
    dest = Path(dest)
    part = dest.with_name(dest.name + '.part')
    state = dest.with_name(dest.name + '.resume.json')
    lockpath = dest.with_name(dest.name + '.download.lock')
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Never follow a planted sidecar symlink or let two writers share a partial.
    for p in (part, state, state.with_suffix('.tmp'), lockpath):
        if p.is_symlink():
            raise OSError('Download sidecar must not be a symlink')
    lockfd = os.open(lockpath, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise OSError('A download of this file is already in progress') from None
        def cancelled():
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled()
        cancelled()
        headers = {'Accept-Encoding': 'identity'}
        def request(extra=None, method=None, target=None):
            # A 429 waits as the server asks (bounded) and tries again a few times.
            for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
                try:
                    return urllib.request.urlopen(urllib.request.Request(target or url, headers={**headers, **(extra or {})}, method=method), context=ctx, timeout=30)
                except urllib.error.HTTPError as exc:
                    if exc.code != 429:
                        raise
                    wait = retry_after_seconds(exc.headers.get('Retry-After') if exc.headers else None, attempt)
                    exc.close()
                    if attempt == RATE_LIMIT_ATTEMPTS:
                        raise RateLimited(wait) from None
                    if cancel is not None:
                        if cancel.wait(wait):
                            cancelled()
                    else:
                        time.sleep(wait)
        # A probe validates ranges instead of trusting Accept-Ranges alone. It also follows the
        # Hub's redirect once: chunks go straight to the final (CDN) URL until it is refused.
        resolved = [url]
        with request({'Range': 'bytes=0-0'}) as response:
            resolved[0] = response.geturl() or url
            cr = response.headers.get('Content-Range', '')
            ranged = response.status == 206 and cr.startswith('bytes 0-0/')
            size = int(cr.split('/')[-1]) if ranged else int(response.headers.get('Content-Length') or 0)
            etag = response.headers.get('ETag', '')
            if etag.startswith('W/'):
                etag = ''
        if expected_size and size and size != expected_size:
            raise OSError('Remote file size differs from the catalog')
        identity = {'url': hashlib.sha256(url.encode()).hexdigest(), 'size': size, 'etag': etag, 'chunk': CHUNK_BYTES}
        done = {}
        if ranged and etag and part.is_file() and part.stat().st_size == size:
            try:
                saved = json.loads(state.read_text())
                stamp = (_signature(part), _signature(state))
                if (saved.get('identity') == identity and getattr(_recent, 'verified', None) == stamp):
                    done = saved['done']
                elif saved.get('identity') == identity:
                    with part.open('rb') as f:
                        for key, digest in saved.get('done', {}).items():
                            cancelled()
                            i = int(key)
                            if i < 0 or i * CHUNK_BYTES >= size:
                                continue
                            f.seek(i * CHUNK_BYTES)
                            if hashlib.sha256(f.read(min(CHUNK_BYTES, size-i*CHUNK_BYTES))).hexdigest() == digest:
                                done[str(i)] = digest
            except (OSError, ValueError, TypeError, AttributeError):
                done = {}
        def checkpoint():
            temp = state.with_suffix('.tmp')
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'w') as f:
                json.dump({'identity': identity, 'done': done}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, state)
        def sequential():
            state.unlink(missing_ok=True)
            cancelled()
            # Range-only servers without validators still get a single contiguous request.
            whole = ranged and size > 0 and not etag
            with request({"Range": f"bytes=0-{size - 1}"} if whole else {}) as response:
                if response.status != 200 and not (whole and response.status == 206 and
                        response.headers.get("Content-Range") == f"bytes 0-{size - 1}/{size}"):
                    raise OSError('Expected a full HTTP response')
                length = int(response.headers.get('Content-Length') or 0)
                expected = expected_size or size or length
                if length and length != expected:
                    raise OSError('Remote file size changed during download')
                if etag and response.headers.get('ETag', etag) != etag:
                    raise OSError('Remote file changed during download')
                fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                count = 0
                with os.fdopen(fd, 'wb') as f:
                    while True:
                        cancelled()
                        data = response.read(1024 * 1024)
                        if not data:
                            break
                        f.write(data)
                        count += len(data)
                        if progress and expected:
                            progress(f'Downloading: {count//1048576}/{expected//1048576} MB ({min(100,count*100//expected)}%)')
                    f.flush()
                    os.fsync(f.fileno())
                if not count or (expected and count != expected):
                    raise OSError('Incomplete HTTP download')
            cancelled()
            part.replace(dest)
        if not ranged or size <= 0 or not etag:
            sequential()
            return
        fd = os.open(part, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'r+b') as f:
            if not done:
                f.truncate(0)
            f.truncate(size)
        checkpoint()
        mutex = threading.Lock()
        last_checkpoint = [time.monotonic()]
        stopped = threading.Event()
        transferred = {}
        initial = sum(min(CHUNK_BYTES, size-int(i)*CHUNK_BYTES) for i in done)
        started = time.monotonic()
        resolve_lock = threading.Lock()
        local = threading.local()
        connections = []

        def resolve_again(refused):
            # Signed CDN URLs expire: ask the original URL for a fresh one (once per refusal).
            with resolve_lock:
                if resolved[0] != refused:
                    return
                with request({'Range': 'bytes=0-0'}) as response:
                    resolved[0] = response.geturl() or url

        def drop_connection():
            conn = getattr(local, 'conn', None)
            local.conn = None
            if conn is not None:
                conn.close()

        def open_range(target, extra):
            """GET a byte range on a kept-alive connection of this worker (or through urllib
            when a proxy is configured for the scheme)."""
            parts = urllib.parse.urlsplit(target)
            proxies = urllib.request.getproxies()
            if parts.scheme in proxies and not urllib.request.proxy_bypass(parts.hostname or ''):
                drop_connection()
                try:
                    return request(extra, target=target)
                except urllib.error.HTTPError as exc:
                    return exc   # judged below like any other answer
            key = (parts.scheme, parts.netloc)
            conn = getattr(local, 'conn', None)
            if conn is None or getattr(local, 'key', None) != key:
                drop_connection()
                if parts.scheme == 'https':
                    conn = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=30, context=ctx)
                elif parts.scheme == 'http':
                    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=30)
                else:
                    raise OSError(f'Unsupported URL scheme {parts.scheme!r}')
                local.conn, local.key = conn, key
                with mutex:
                    connections.append(conn)
            path = parts.path or '/'
            if parts.query:
                path += '?' + parts.query
            conn.request('GET', path, headers={**headers, **extra})
            return conn.getresponse()

        def fetch_chunk(i, start, end):
            extra = {'Range': f'bytes={start}-{end}'}
            if etag:
                extra['If-Range'] = etag
            target = resolved[0]
            response = open_range(target, extra)
            try:
                if response.status in (301, 302, 303, 307, 308) and response.headers.get('Location'):
                    with resolve_lock:
                        resolved[0] = urllib.parse.urljoin(target, response.headers['Location'])
                    raise _Expired('Redirected')
                if response.status == 429:
                    raise RateLimited(retry_after_seconds(response.headers.get('Retry-After')))
                if response.status in (401, 403, 410) and target != url:
                    raise _Expired(f'HTTP {response.status} from the resolved URL', refused=target)
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                    raise RangeUnsupported(f'Server did not honor the requested byte range (HTTP {response.status})')
                if etag and response.headers.get('ETag', etag) != etag:
                    raise RangeUnsupported('Remote file changed during download')
                digest = hashlib.sha256()
                count = 0
                fd = os.open(part, os.O_RDWR | os.O_NOFOLLOW)
                with os.fdopen(fd, 'r+b') as f:
                    f.seek(start)
                    while count < end-start+1:
                        cancelled()
                        if stopped.is_set():
                            raise _Stopped()
                        data = response.read(min(1024*1024, end-start+1-count))
                        if not data:
                            raise OSError('Truncated HTTP byte range')
                        f.write(data)
                        digest.update(data)
                        count += len(data)
                        with mutex:
                            transferred[i] = count
                    if response.read(1):
                        raise OSError('Oversized HTTP byte range')
                    f.flush()
                    os.fsync(f.fileno())
            except BaseException:
                # Failed, cancelled or stopped: the connection may hold an unread body, never reuse it.
                response.close()
                drop_connection()
                raise
            with mutex:
                done[str(i)] = digest.hexdigest()
                if time.monotonic() - last_checkpoint[0] >= CHECKPOINT_SECONDS:
                    checkpoint()
                    last_checkpoint[0] = time.monotonic()

        def chunk(i):
            if stopped.is_set():
                return
            cancelled()
            start = i * CHUNK_BYTES
            end = min(size, start + CHUNK_BYTES) - 1
            try:
                attempt = 0
                limited = 0
                while True:
                    if stopped.is_set():
                        return
                    cancelled()
                    try:
                        fetch_chunk(i, start, end)
                        return
                    except _Stopped:
                        return
                    except RateLimited as exc:
                        # Not a broken chunk: wait as asked, with its own bounded budget.
                        with mutex:
                            transferred[i] = 0
                        limited += 1
                        if limited >= RATE_LIMIT_ATTEMPTS:
                            raise
                        if stopped.wait(exc.retry_after or retry_after_seconds(None, limited)):
                            return
                        continue
                    except (OSError, http.client.HTTPException) as exc:
                        with mutex:
                            transferred[i] = 0
                        attempt += 1
                        if attempt >= CHUNK_ATTEMPTS:
                            if isinstance(exc, OSError):
                                raise
                            raise OSError(f'HTTP error: {exc!r}') from exc
                        if isinstance(exc, _Expired):
                            # Not the chunk's fault: a fresh URL, then retry at once.
                            if exc.refused:
                                try:
                                    resolve_again(exc.refused)
                                except OSError:
                                    pass   # counted as this attempt; the next one tries again
                            continue
                        pause = CHUNK_BACKOFF_SECONDS[min(attempt - 1, len(CHUNK_BACKOFF_SECONDS) - 1)]
                        if pause and stopped.wait(pause):
                            return
            except BaseException:
                stopped.set()
                raise
        failure = None
        width = max(1, min(workers, 32))
        remaining = iter(range((size + CHUNK_BYTES - 1) // CHUNK_BYTES))
        finished_bytes = initial
        with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
            pending = {}
            while True:
                while len(pending) < width * 2 and not stopped.is_set():
                    i = next(remaining, None)
                    if i is None:
                        break
                    if str(i) not in done:
                        pending[pool.submit(chunk, i)] = i
                if not pending:
                    break
                completed, _ = concurrent.futures.wait(pending, timeout=.25, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in completed:
                    i = pending.pop(future)
                    with mutex:
                        finished_bytes += transferred.pop(i, 0)
                    try:
                        future.result()
                    except BaseException as exc:
                        if failure is None:
                            failure = exc
                with mutex:
                    received = finished_bytes + sum(transferred.values())
                if progress:
                    speed = (received-initial)/max(time.monotonic()-started, .001)
                    progress(f'Downloading: {received//1048576}/{size//1048576} MB ({min(100,received*100//size)}%) · {speed/1e6:.1f} MB/s')
        for conn in connections:
            conn.close()
        with mutex:
            checkpoint()   # whatever was verified survives a cancel or a failure
            _recent.verified = (_signature(part), _signature(state))
        cancelled()
        if isinstance(failure, RangeUnsupported) and not done:
            # The probe got a range but no chunk ever did, even after retries: a server that
            # only pretends to support ranges. Nothing verified is lost by reading it whole.
            sequential()
            return
        if failure:
            # Verified chunks stay in the manifest; the next attempt fetches only the rest.
            raise failure
        if len(done) != (size+CHUNK_BYTES-1)//CHUNK_BYTES:
            raise OSError('Download has incomplete chunks')
        part.replace(dest)
        state.unlink(missing_ok=True)
    finally:
        os.close(lockfd)
