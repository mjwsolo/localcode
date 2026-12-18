"""Mid-download hiccups are retried per chunk; connections and the resolved URL are reused."""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from localcode.transfer import download

CHUNK = 65536
DATA = bytes(range(256)) * 4096   # 1 MiB, 16 chunks


@pytest.fixture
def cdn(monkeypatch, loopback_listener):
    """/model answers 302 to /cdn/model (like the Hub's resolve URL); /cdn serves ranges over
    HTTP/1.1 keep-alive. ``state`` scripts failures and counts requests and connections."""
    monkeypatch.setattr('localcode.transfer.CHUNK_BYTES', CHUNK)
    monkeypatch.setattr('localcode.transfer.CHECKPOINT_SECONDS', 0)
    monkeypatch.setattr('localcode.transfer.CHUNK_BACKOFF_SECONDS', (0,))
    state = {'resolve_hits': 0, 'full_gets': 0, 'connections': set(), 'fail': {}, 'etag_flip': {},
             'forbid_once': False, 'forbidden': 0, 'limit': {}, 'limit_probe': 0, 'limited': 0,
             'lock': threading.Lock()}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_):
            pass

        def do_GET(self):
            with state['lock']:
                state['connections'].add(self.client_address)
            if self.path == '/model':
                with state['lock']:
                    state['resolve_hits'] += 1
                self.send_response(302)
                self.send_header('Location', f'/cdn/model?sig={state["resolve_hits"]}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            raw = self.headers.get('Range')
            if not raw:
                with state['lock']:
                    state['full_gets'] += 1
                self._send(200, DATA, '"v1"')
                return
            start, end = map(int, raw[6:].split('-'))
            with state['lock']:
                probe = start == 0 and end == 0
                if (probe and state['limit_probe']) or (not probe and state['limit'].get(start, 0)):
                    if probe:
                        state['limit_probe'] -= 1
                    else:
                        state['limit'][start] -= 1
                    state['limited'] += 1
                    self.send_response(429)
                    self.send_header('Retry-After', '0')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                if state['forbid_once'] and start > 0 and 'sig=1' in self.path:
                    state['forbidden'] += 1
                    self._send(403, b'expired', '"v1"')
                    return
                left = state['fail'].get(start, 0)
                if left:
                    state['fail'][start] = left - 1
                    # A CDN hiccup: the whole file instead of the range. Never read by the client.
                    self._send(200, DATA, '"v1"')
                    return
                flip = state['etag_flip'].get(start, 0)
                if flip:
                    state['etag_flip'][start] = flip - 1
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{len(DATA)}')
            self.send_header('ETag', '"other-node"' if flip else '"v1"')
            body = DATA[start:end + 1]
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send(self, status, body, etag):
            self.send_response(status)
            self.send_header('ETag', etag)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_port}/model', state
    server.shutdown()
    server.server_close()
    thread.join()


def test_one_unranged_answer_is_retried_not_a_restart(cdn, tmp_path):
    url, state = cdn
    state['fail'] = {5 * CHUNK: 1, 9 * CHUNK: 2}
    dest = tmp_path / 'm.gguf'
    download(url, dest, workers=4)
    assert dest.read_bytes() == DATA
    assert state['full_gets'] == 0, 'never fell back to reading the whole file again'


def test_an_etag_from_another_cdn_node_is_retried(cdn, tmp_path):
    url, state = cdn
    state['etag_flip'] = {3 * CHUNK: 1}
    dest = tmp_path / 'm.gguf'
    download(url, dest, workers=2)
    assert dest.read_bytes() == DATA
    assert state['full_gets'] == 0


def test_resolves_once_and_keeps_connections_alive(cdn, tmp_path):
    url, state = cdn
    dest = tmp_path / 'm.gguf'
    download(url, dest, workers=2)
    assert dest.read_bytes() == DATA
    assert state['resolve_hits'] == 1, 'the Hub redirect is followed once, not per chunk'
    # The probe's connection plus one kept-alive connection per worker, not one per chunk.
    assert len(state['connections']) <= 4


def test_a_refused_cdn_url_is_resolved_again(cdn, tmp_path):
    url, state = cdn
    state['forbid_once'] = True
    dest = tmp_path / 'm.gguf'
    download(url, dest, workers=2)
    assert dest.read_bytes() == DATA
    assert state['forbidden'] >= 1 and state['resolve_hits'] == 2
    assert state['full_gets'] == 0


def test_a_chunk_that_keeps_failing_keeps_verified_chunks(cdn, tmp_path):
    import json
    url, state = cdn
    state['fail'] = {4 * CHUNK: 99}
    dest = tmp_path / 'm.gguf'
    with pytest.raises(OSError):
        download(url, dest, workers=1)
    assert not dest.exists()
    saved = json.loads(dest.with_name(dest.name + '.resume.json').read_text())
    assert {'0', '1', '2', '3'} <= set(saved['done'])
    # The next attempt fetches only what is missing.
    state['fail'] = {}
    download(url, dest, workers=2)
    assert dest.read_bytes() == DATA
    assert state['full_gets'] == 0


def test_rate_limits_wait_as_asked_then_continue(cdn, tmp_path, monkeypatch):
    monkeypatch.setattr('localcode.transfer.RATE_LIMIT_MIN_WAIT', 0)
    url, state = cdn
    state['limit_probe'] = 2
    state['limit'] = {2 * CHUNK: 3, 7 * CHUNK: 1}
    dest = tmp_path / 'm.gguf'
    download(url, dest, workers=2)
    assert dest.read_bytes() == DATA
    assert state['limited'] == 6


def test_a_rate_limit_that_never_lifts_says_so(cdn, tmp_path, monkeypatch):
    from localcode import bootstrap
    from localcode.transfer import RateLimited
    monkeypatch.setattr('localcode.transfer.RATE_LIMIT_MIN_WAIT', 0)
    url, state = cdn
    state['limit'] = {CHUNK: 99}
    with pytest.raises(RateLimited) as err:
        download(url, tmp_path / 'm.gguf', workers=2)
    assert bootstrap._classify_download_error(err.value) == 'rate_limited'
    assert bootstrap._format_download_error('rate_limited', err.value) == (
        'Hugging Face is limiting downloads right now, try again in a few minutes.')


def test_retry_after_is_bounded():
    from localcode.transfer import RATE_LIMIT_MAX_WAIT, retry_after_seconds
    assert retry_after_seconds('5') == 5
    assert retry_after_seconds('86400') == RATE_LIMIT_MAX_WAIT
    assert retry_after_seconds(None, 3) == 8
    assert retry_after_seconds('Wed, 21 Oct 2015 07:28:00 GMT') == 1.0   # a date in the past
    assert retry_after_seconds('nonsense', 1) == 2
