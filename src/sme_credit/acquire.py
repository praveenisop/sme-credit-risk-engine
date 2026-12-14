"""Download the official SBA 7(a) CSV files into data/raw/, safely.

Design notes:
- Only URLs listed in configs/sba_7a.toml are fetched.
- Each download goes to ``<name>.part`` and is renamed only after the byte count
  matches the server's Content-Length and the expected size in the config.
- Interrupted downloads resume with an HTTP Range request. If the server ignores
  the Range header, the partial file is restarted from zero.
- Transient failures are retried with exponential backoff.
- Finished files are made read-only so that accidental edits are blocked.
- A manifest (data/raw/download_manifest.json) records source, timestamp, size
  and SHA-256 for every file. data/raw/ is gitignored, so the manifest is not
  committed either.

This module only downloads and verifies bytes. It never parses or prints
borrower-level content.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import stat
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

CHUNK_BYTES = 1024 * 1024  # 1 MiB
USER_AGENT = "sme-credit-risk-engine/0.1 (learning project; data acquisition)"
RETRYABLE = (
    urllib.error.URLError,
    http.client.HTTPException,
    TimeoutError,
    ConnectionError,
    OSError,
)


class DownloadError(RuntimeError):
    """Raised when a file cannot be downloaded and verified."""


@dataclass(frozen=True)
class Resource:
    name: str
    url: str
    expected_bytes: int


@dataclass
class ManifestEntry:
    name: str
    url: str
    bytes: int
    sha256: str
    server_last_modified: str | None
    server_etag: str | None
    downloaded_at_utc: str
    attempts: int


def load_resources(config_path: Path) -> list[Resource]:
    """Read the resource list from configs/sba_7a.toml, refusing other hosts."""
    with Path(config_path).open("rb") as f:
        raw = tomllib.load(f)
    resources = []
    for entry in raw["resource"]:
        url = entry["url"]
        if not url.startswith("https://data.sba.gov/"):
            raise ValueError(f"URL is not on the official SBA host: {url}")
        resources.append(
            Resource(
                name=entry["name"],
                url=url,
                expected_bytes=int(entry["expected_bytes"]),
            )
        )
    return resources


def _head(url: str, timeout: float) -> dict[str, str]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return {k.lower(): v for k, v in resp.headers.items()}


def _open_range(url: str, start: int, timeout: float):
    headers = {"User-Agent": USER_AGENT}
    if start > 0:
        headers["Range"] = f"bytes={start}-"
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK_BYTES), b""):
            h.update(block)
    return h.hexdigest()


def _fetch_into_part(resource: Resource, part: Path, timeout: float) -> dict[str, str]:
    """Append the remaining bytes to ``part``. Returns the response headers used."""
    start = part.stat().st_size if part.exists() else 0
    if start > resource.expected_bytes:
        part.unlink()  # corrupt or oversize partial file: start again
        start = 0
    if start == resource.expected_bytes:
        return {}  # already complete; a Range request past the end would fail with 416

    with _open_range(resource.url, start, timeout) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        status = resp.status
        if start > 0 and status != 206:
            # Server ignored the Range header; restart from zero.
            part.unlink(missing_ok=True)
            start = 0
        mode = "ab" if start > 0 else "wb"
        with part.open(mode) as out:
            while True:
                block = resp.read(CHUNK_BYTES)
                if not block:
                    break
                out.write(block)
    return headers


def download_resource(
    resource: Resource,
    dest_dir: Path,
    retries: int = 6,
    timeout: float = 60.0,
    backoff_seconds: float = 2.0,
) -> ManifestEntry:
    """Download one resource with resume and retries, then verify and lock it."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / resource.name
    part = dest_dir / (resource.name + ".part")

    if final.exists():
        if final.stat().st_size == resource.expected_bytes:
            return _entry_for_existing(resource, final, attempts=0)
        raise DownloadError(
            f"{final.name} exists with the wrong size; not overwriting it. "
            "Move it aside after checking, then retry."
        )

    head = _head(resource.url, timeout)
    server_len = int(head.get("content-length", -1))
    if server_len != resource.expected_bytes:
        raise DownloadError(
            f"{resource.name}: server Content-Length {server_len} does not match "
            f"expected {resource.expected_bytes}. Config may be out of date."
        )

    attempts = 0
    last_error: Exception | None = None
    while attempts < retries:
        attempts += 1
        try:
            headers = _fetch_into_part(resource, part, timeout)
            got = part.stat().st_size
            if got != resource.expected_bytes:
                raise DownloadError(
                    f"incomplete: {got} of {resource.expected_bytes} bytes"
                )
            os.replace(part, final)
            os.chmod(final, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # 0o444
            return ManifestEntry(
                name=resource.name,
                url=resource.url,
                bytes=got,
                sha256=sha256_of(final),
                server_last_modified=head.get("last-modified"),
                server_etag=head.get("etag") or headers.get("etag"),
                downloaded_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
                attempts=attempts,
            )
        except RETRYABLE + (DownloadError,) as exc:
            last_error = exc
            if attempts >= retries:
                break
            time.sleep(backoff_seconds * (2 ** (attempts - 1)))

    raise DownloadError(
        f"{resource.name}: failed after {attempts} attempts; last error: {last_error}. "
        f"The partial file {part.name} is kept, so the next run resumes."
    )


def _entry_for_existing(
    resource: Resource, final: Path, attempts: int
) -> ManifestEntry:
    return ManifestEntry(
        name=resource.name,
        url=resource.url,
        bytes=final.stat().st_size,
        sha256=sha256_of(final),
        server_last_modified=None,
        server_etag=None,
        downloaded_at_utc="(already present; not re-downloaded)",
        attempts=attempts,
    )


def write_manifest(entries: list[ManifestEntry], path: Path) -> None:
    payload = {
        "description": "SBA 7(a) FOIA CSV downloads. Raw data: do not commit.",
        "entries": [asdict(e) for e in entries],
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    import argparse

    from sme_credit.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--resources",
        type=Path,
        default=None,
        help="Path to the resource config. Default: configs/sba_7a.toml.",
    )
    args = parser.parse_args()

    cfg = load_config()
    resources_path = args.resources or (cfg.paths.root / "configs" / "sba_7a.toml")
    resources = load_resources(resources_path)

    entries = []
    for res in resources:
        print(f"[{res.name}] expected {res.expected_bytes:,} bytes", flush=True)
        entry = download_resource(res, cfg.paths.raw_data)
        print(f"[{res.name}] ok sha256={entry.sha256}", flush=True)
        entries.append(entry)

    write_manifest(entries, cfg.paths.raw_data / "download_manifest.json")
    print("manifest written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
