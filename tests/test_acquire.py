"""Offline tests for the download logic.

A local HTTP server stands in for data.sba.gov, so these tests never touch the
network or the real SBA files. The payload is random bytes (simulated).
"""

import hashlib
import http.server
import os
import re
import stat
import threading
from pathlib import Path

import pytest

from sme_credit import acquire
from sme_credit.acquire import DownloadError, Resource, download_resource

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB of deterministic simulated bytes


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    # Small read chunks so that an interruption leaves complete chunks on disk.
    monkeypatch.setattr(acquire, "CHUNK_BYTES", 64 * 1024)


class _State:
    def __init__(self):
        self.ranges = []
        self.get_count = 0
        self.truncate_first_get_at = None  # send this many bytes, then drop
        self.ignore_range = False
        self.fail_first_n = 0


def _make_handler(state: _State, payload: bytes):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output quiet
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Last-Modified", "Fri, 30 Oct 2026 15:41:30 GMT")
            self.send_header("ETag", '"test-etag"')
            self.end_headers()

        def do_GET(self):
            state.get_count += 1
            if state.fail_first_n > 0:
                state.fail_first_n -= 1
                self.send_error(503)
                return
            start = 0
            rng = self.headers.get("Range")
            state.ranges.append(rng)
            if rng and not state.ignore_range:
                m = re.match(r"bytes=(\d+)-", rng)
                start = int(m.group(1))
                body = payload[start:]
                self.send_response(206)
            else:
                body = payload
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state.truncate_first_get_at is not None and state.get_count == 1:
                self.wfile.write(body[: state.truncate_first_get_at])
                self.wfile.flush()
                self.close_connection = True
                state.truncate_first_get_at = None
                return
            self.wfile.write(body)

    return Handler


@pytest.fixture()
def server():
    state = _State()
    httpd = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_handler(state, PAYLOAD)
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/test.csv"
    yield state, url
    httpd.shutdown()
    httpd.server_close()


def _resource(url: str, size: int = len(PAYLOAD)) -> Resource:
    return Resource(name="test.csv", url=url, expected_bytes=size)


def test_full_download_is_verified_and_locked(tmp_path: Path, server):
    _, url = server
    entry = download_resource(_resource(url), tmp_path, backoff_seconds=0)
    final = tmp_path / "test.csv"
    assert final.read_bytes() == PAYLOAD
    assert entry.bytes == len(PAYLOAD)
    assert entry.sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert entry.server_last_modified == "Fri, 30 Oct 2026 15:41:30 GMT"
    assert entry.attempts == 1
    assert not (tmp_path / "test.csv.part").exists()
    assert stat.S_IMODE(os.stat(final).st_mode) == 0o444


def test_interrupted_download_resumes_with_range(tmp_path: Path, server):
    state, url = server
    state.truncate_first_get_at = 300_000  # first response is cut short
    entry = download_resource(_resource(url), tmp_path, backoff_seconds=0)
    assert (tmp_path / "test.csv").read_bytes() == PAYLOAD
    assert entry.attempts == 2
    assert state.get_count == 2
    # The 300000 bytes received before the cut were kept; the retry resumes there.
    assert state.ranges == [None, "bytes=300000-"]


def test_server_ignoring_range_restarts_from_zero(tmp_path: Path, server):
    state, url = server
    state.truncate_first_get_at = 300_000
    state.ignore_range = True  # the resume request gets a full 200 response
    download_resource(_resource(url), tmp_path, backoff_seconds=0)
    assert (tmp_path / "test.csv").read_bytes() == PAYLOAD


def test_transient_server_errors_are_retried(tmp_path: Path, server):
    state, url = server
    state.fail_first_n = 2
    entry = download_resource(_resource(url), tmp_path, retries=5, backoff_seconds=0)
    assert entry.attempts == 3
    assert (tmp_path / "test.csv").read_bytes() == PAYLOAD


def test_persistent_failure_keeps_partial_and_raises(tmp_path: Path, server):
    state, url = server
    state.fail_first_n = 10
    with pytest.raises(DownloadError, match="failed after 2 attempts"):
        download_resource(_resource(url), tmp_path, retries=2, backoff_seconds=0)
    assert not (tmp_path / "test.csv").exists()


def test_size_mismatch_with_config_is_refused_before_download(tmp_path: Path, server):
    state, url = server
    with pytest.raises(DownloadError, match="does not match expected"):
        download_resource(_resource(url, size=12345), tmp_path, backoff_seconds=0)
    assert state.get_count == 0
    assert not (tmp_path / "test.csv").exists()


def test_existing_file_is_never_overwritten(tmp_path: Path, server):
    _, url = server
    (tmp_path / "test.csv").write_bytes(b"not the right size")
    with pytest.raises(DownloadError, match="not overwriting"):
        download_resource(_resource(url), tmp_path, backoff_seconds=0)
    assert (tmp_path / "test.csv").read_bytes() == b"not the right size"


def test_existing_correct_file_is_reused_without_network(tmp_path: Path, server):
    state, url = server
    (tmp_path / "test.csv").write_bytes(PAYLOAD)
    entry = download_resource(_resource(url), tmp_path, backoff_seconds=0)
    assert state.get_count == 0
    assert entry.attempts == 0
    assert entry.sha256 == hashlib.sha256(PAYLOAD).hexdigest()


def test_complete_part_file_is_renamed_without_refetching(tmp_path: Path, server):
    state, url = server
    (tmp_path / "test.csv.part").write_bytes(PAYLOAD)
    download_resource(_resource(url), tmp_path, backoff_seconds=0)
    assert (tmp_path / "test.csv").read_bytes() == PAYLOAD
    assert state.get_count == 0


def test_only_official_sba_urls_are_accepted(tmp_path: Path):
    cfg = tmp_path / "res.toml"
    cfg.write_text(
        '[[resource]]\nname = "x.csv"\nurl = "https://example.com/x.csv"\n'
        "expected_bytes = 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not on the official SBA host"):
        acquire.load_resources(cfg)


def test_project_resource_config_lists_four_7a_files():
    from sme_credit.config import load_config

    path = load_config().paths.root / "configs" / "sba_7a.toml"
    resources = acquire.load_resources(path)
    assert len(resources) == 4
    assert all(r.url.startswith("https://data.sba.gov/") for r in resources)
    assert all("7a" in r.name for r in resources)
    assert sum(r.expected_bytes for r in resources) == 909_017_482


def test_manifest_round_trip(tmp_path: Path):
    entry = acquire.ManifestEntry(
        name="a.csv",
        url="https://data.sba.gov/x/a.csv",
        bytes=3,
        sha256="0" * 64,
        server_last_modified=None,
        server_etag=None,
        downloaded_at_utc="2026-12-14T00:00:00+00:00",
        attempts=1,
    )
    out = tmp_path / "m.json"
    acquire.write_manifest([entry], out)
    text = out.read_text(encoding="utf-8")
    assert '"sha256": "' + "0" * 64 + '"' in text
    assert "Raw data: do not commit" in text
