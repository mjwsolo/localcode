"""Test the parallel download workflow — edge cases and real HuggingFace download."""
import os
import sys
import tempfile
import threading
import http.server
import pytest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from localcode.bootstrap import _download_parallel, download_model, get_model_path
from localcode.models_catalog import CHOICES

# Only external Hugging Face checks are opt-in. Loopback failure/integrity
# checks run in ordinary CI.
external_network = pytest.mark.skipif(
    os.environ.get("LOCALCODE_RUN_NETWORK_TESTS") != "1",
    reason="set LOCALCODE_RUN_NETWORK_TESTS=1 to run network/socket integration tests",
)

# The model catalog is the source of truth for HF URLs. Pick the first
# entry so the suite still exercises a real download target without the
# old hardcoded `_MODEL_URL` constant.
_CATALOG_ENTRY = CHOICES[0]
_MODEL_URL = f"https://huggingface.co/{_CATALOG_ENTRY.hf_repo}/resolve/main/{_CATALOG_ENTRY.filename}"


# ── Test 1: HEAD request to HuggingFace actually works ──
@external_network
def test_hf_head_request():
    """Verify HF returns Content-Length and Accept-Ranges."""
    import urllib.request
    req = urllib.request.Request(_MODEL_URL, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            size = int(resp.headers.get("Content-Length", 0))
            ranges = resp.headers.get("Accept-Ranges", "none")
            print(f"  Content-Length: {size:,} bytes ({size / (1024**3):.1f} GB)")
            print(f"  Accept-Ranges: {ranges}")
            assert size > 1_000_000_000, f"Expected >1GB, got {size}"
            assert ranges == "bytes", f"Expected 'bytes', got '{ranges}'"
            print("  ✓ PASS")
    except Exception as e:
        print(f"  ✗ FAIL: {e}")
        raise


# ── Test 2: Range request actually works (download first 1MB) ──
@external_network
def test_hf_range_request():
    """Verify partial content download works."""
    import urllib.request
    req = urllib.request.Request(_MODEL_URL)
    req.add_header("Range", "bytes=0-1048575")  # first 1MB
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = resp.status
            data = resp.read()
            print(f"  HTTP status: {status}")
            print(f"  Received: {len(data):,} bytes")
            assert status == 206, f"Expected 206 Partial Content, got {status}"
            assert len(data) == 1048576, f"Expected 1MB, got {len(data)}"
            print("  ✓ PASS")
    except Exception as e:
        print(f"  ✗ FAIL: {e}")
        raise


# ── Test 3: Parallel download on a small real file ──
@external_network
def test_parallel_small_file():
    """Download a small file from HF in parallel to verify chunk assembly."""
    import urllib.request
    # Use a tiny file from the same repo — the config.json
    test_url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/README.md"
    with tempfile.TemporaryDirectory() as tmpdir:
        dest = Path(tmpdir) / "test_readme.md"
        progress_msgs = []
        def on_progress(msg):
            progress_msgs.append(msg)

        try:
            _download_parallel(test_url, dest, num_threads=4, on_progress=on_progress)
            size = dest.stat().st_size
            print(f"  Downloaded: {size:,} bytes")
            print(f"  Progress callbacks: {len(progress_msgs)}")
            assert size > 100, f"File too small: {size}"
            # Verify it's valid text
            content = dest.read_text()
            assert len(content) > 50, "Content too short"
            print(f"  Content starts with: {content[:80]!r}")
            print("  ✓ PASS")
        except Exception as e:
            print(f"  ✗ FAIL: {e}")
            raise


# ── Test 4: Parallel download with 8 threads on first 10MB of model ──
@external_network
def test_parallel_chunked_model_fragment():
    """Download first 10MB of the actual model using range requests to verify chunking."""
    import urllib.request
    # We can't download the whole 10GB in a test, but we can verify the parallel
    # mechanism works by downloading a small piece and checking integrity
    with tempfile.TemporaryDirectory() as tmpdir:
        dest = Path(tmpdir) / "fragment.bin"
        # Download 10MB single-threaded as reference
        req = urllib.request.Request(_MODEL_URL)
        req.add_header("Range", "bytes=0-10485759")  # 10MB
        with urllib.request.urlopen(req, timeout=30) as resp:
            reference = resp.read()
        print(f"  Reference (single): {len(reference):,} bytes")

        # Now download same 10MB but with our parallel function on a local server
        # that serves the reference data — this tests the chunking logic
        class RangeHandler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(reference)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self):
                range_header = self.headers.get("Range", "")
                if range_header.startswith("bytes="):
                    parts = range_header[6:].split("-")
                    start = int(parts[0])
                    end = int(parts[1]) if parts[1] else len(reference) - 1
                    chunk = reference[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(reference)}")
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(reference)))
                    self.end_headers()
                    self.wfile.write(reference)

            def log_message(self, format, *args):
                pass  # suppress logs

        server = http.server.HTTPServer(("127.0.0.1", 0), RangeHandler)
        port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        try:
            _download_parallel(f"http://127.0.0.1:{port}/model.bin", dest, num_threads=8)
            result = dest.read_bytes()
            print(f"  Parallel result: {len(result):,} bytes")
            assert len(result) == len(reference), f"Size mismatch: {len(result)} vs {len(reference)}"
            assert result == reference, "Content mismatch! Chunks assembled incorrectly"
            print("  ✓ PASS — chunks assembled correctly")
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=5)


# ── Test 5: Fallback when server doesn't support ranges ──
@pytest.mark.usefixtures("loopback_listener")
def test_fallback_no_ranges():
    """Verify single-threaded fallback when Accept-Ranges is not supported."""
    test_data = b"Hello world! " * 1000  # ~13KB

    class NoRangeHandler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(test_data)))
            # No Accept-Ranges header
            self.end_headers()

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(test_data)))
            self.end_headers()
            self.wfile.write(test_data)

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), NoRangeHandler)
    port = server.server_address[1]
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    with tempfile.TemporaryDirectory() as tmpdir:
        dest = Path(tmpdir) / "norange.bin"
        try:
            _download_parallel(f"http://127.0.0.1:{port}/file.bin", dest, num_threads=4)
            result = dest.read_bytes()
            assert result == test_data, "Content mismatch in fallback mode"
            print(f"  Fallback downloaded: {len(result):,} bytes")
            print("  ✓ PASS")
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=5)


# ── Test 6: Error handling — bad URL ──
def test_bad_url():
    """Verify clean error on unreachable URL."""
    with tempfile.TemporaryDirectory() as tmpdir:
        dest = Path(tmpdir) / "bad.bin"
        with pytest.raises(Exception):
            _download_parallel("http://127.0.0.1:1/nonexistent", dest, num_threads=4)
        assert not dest.exists() or dest.stat().st_size == 0


# ── Test 7: Partial failure — one chunk fails ──
@pytest.mark.usefixtures("loopback_listener")
@pytest.mark.parametrize("persistent", [False, True])
def test_partial_chunk_failure(monkeypatch, persistent):
    """One failed chunk is fetched again (a 5xx mid-download is a hiccup, not the end); a chunk
    that keeps failing stops the download without a final file, and the verified chunks stay
    in the manifest for the next attempt."""
    import json as _json
    monkeypatch.setattr("localcode.transfer.CHUNK_BYTES", 65536)
    monkeypatch.setattr("localcode.transfer.CHUNK_BACKOFF_SECONDS", (0,))
    test_data = bytes(range(256)) * 4096  # 1MB
    fail_count = [0]

    class FailingHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            range_header = self.headers.get("Range", "")
            parts = range_header[6:].split("-")
            start = int(parts[0])
            end = int(parts[1]) if parts[1] else len(test_data) - 1
            if start == 3 * 65536:
                fail_count[0] += 1
                if persistent or fail_count[0] == 1:
                    self.send_error(500, "Simulated failure")
                    return
            chunk = test_data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(test_data)}")
            self.send_header("ETag", '"v1"')
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FailingHandler)
    port = server.server_address[1]
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "partial.bin"
            url = f"http://127.0.0.1:{port}/file.bin"
            if not persistent:
                _download_parallel(url, dest, num_threads=4)
                assert dest.read_bytes() == test_data
                assert fail_count[0] == 2
                return
            with pytest.raises(OSError):
                _download_parallel(url, dest, num_threads=1)
            assert not dest.exists(), "a failed download never becomes the final file"
            from localcode.transfer import CHUNK_ATTEMPTS
            assert fail_count[0] == CHUNK_ATTEMPTS
            saved = _json.loads(dest.with_name(dest.name + ".resume.json").read_text())
            assert {"0", "1", "2"} <= set(saved["done"]), "verified chunks are kept"
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)


# ── Test 8: download_model skips if file exists ──
def test_download_model_skip_existing(tmp_path):
    """An existing verified model returns without network work."""
    model = tmp_path / "existing.gguf"
    model.write_bytes(b"fixture")
    with patch("localcode.bootstrap.get_model_path", return_value=model), \
         patch("localcode.bootstrap._download_parallel") as download:
        ok, path = download_model(_CATALOG_ENTRY)
    assert ok and path == str(model)
    download.assert_not_called()


# ── Test 9: Verify concurrent file writes don't corrupt ──
@pytest.mark.usefixtures("loopback_listener")
def test_concurrent_writes_integrity(monkeypatch):
    monkeypatch.setattr("localcode.transfer.CHUNK_BYTES", 65536)
    """Each thread writes to its own file region — verify no overlap/corruption."""
    # Create deterministic data where each byte position has a known value
    size = 1024 * 1024  # 1MB
    test_data = bytes(range(256)) * (size // 256)

    class IntegrityHandler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(test_data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            range_header = self.headers.get("Range", "")
            if range_header.startswith("bytes="):
                parts = range_header[6:].split("-")
                start = int(parts[0])
                end = int(parts[1]) if parts[1] else len(test_data) - 1
                chunk = test_data[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(test_data)}")
                self.end_headers()
                self.wfile.write(chunk)

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), IntegrityHandler)
    port = server.server_address[1]
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    with tempfile.TemporaryDirectory() as tmpdir:
        dest = Path(tmpdir) / "integrity.bin"
        try:
            _download_parallel(f"http://127.0.0.1:{port}/file.bin", dest, num_threads=8)
            result = dest.read_bytes()
            assert result == test_data, "Data corruption detected!"
            # Also check specific chunk boundaries
            chunk_size = len(test_data) // 8
            for i in range(8):
                start = i * chunk_size
                end = len(test_data) if i == 7 else (i + 1) * chunk_size
                assert result[start:end] == test_data[start:end], f"Corruption at chunk {i} boundary"
            print(f"  Verified {len(result):,} bytes, all 8 chunk boundaries correct")
            print("  ✓ PASS")
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=5)


if __name__ == "__main__":
    tests = [
        ("1. HuggingFace HEAD request", test_hf_head_request),
        ("2. HuggingFace range request", test_hf_range_request),
        ("3. Parallel download (small HF file)", test_parallel_small_file),
        ("4. Parallel chunked assembly (10MB model fragment)", test_parallel_chunked_model_fragment),
        ("5. Fallback (no range support)", test_fallback_no_ranges),
        ("6. Bad URL error handling", test_bad_url),
        ("7. Partial chunk failure cleanup", test_partial_chunk_failure),
        ("8. Skip existing model", test_download_model_skip_existing),
        ("9. Concurrent write integrity", test_concurrent_writes_integrity),
    ]

    passed = 0
    failed = 0
    for name, test_fn in tests:
        print(f"\n{'='*50}")
        print(f"Test {name}")
        print('='*50)
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print('='*50)
    sys.exit(1 if failed else 0)
