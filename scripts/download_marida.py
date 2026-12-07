#!/usr/bin/env python3
"""Download and extract the MARIDA dataset from Zenodo (resume + md5).

The Zenodo connection can drop on large transfers, so the download loop
reopens the request with an HTTP Range header and appends until complete.
"""

import argparse
import hashlib
import http.client
import socket
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/5151941/files/MARIDA.zip?download=1"
MD5 = "9bf32266f6e3711c9dfa3699b856c76f"


def _expected_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "cs4814-marida/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers.get("Content-Length", 0))


def download(url: str, destination: Path, attempts: int = 20) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = _expected_size(url)
    print(f"Archive size: {total / 1e6:.0f} MB", file=sys.stderr)
    next_report = 0
    for attempt in range(1, attempts + 1):
        existing = destination.stat().st_size if destination.exists() else 0
        if total and existing >= total:
            break
        if attempt > 1:
            wait = min(2 ** min(attempt - 2, 4), 16)
            print(f"\nRetry {attempt}/{attempts} from {existing / 1e6:.0f} MB "
                  f"in {wait}s", file=sys.stderr)
            time.sleep(wait)
        headers = {"User-Agent": "cs4814-marida/1.0"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                # Only append when the server confirms it is sending bytes from
                # exactly the offset we asked for; otherwise restart cleanly.
                content_range = response.headers.get("Content-Range", "")
                requested = existing if existing else 0
                confirmed = (response.status == 206 and
                             content_range.startswith(f"bytes {requested}-"))
                can_append = existing > 0 and confirmed
                mode = "ab" if can_append else "wb"
                if not can_append:
                    existing = 0
                with destination.open(mode) as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                        existing += len(chunk)
                        if existing >= next_report:
                            print(f"\rDownloaded {existing / 1e6:.0f} / "
                                  f"{total / 1e6:.0f} MB", end="", flush=True,
                                  file=sys.stderr)
                            next_report = existing + 50_000_000
        except (socket.timeout, ConnectionResetError, http.client.IncompleteRead,
                urllib.error.URLError) as exc:
            print(f"\nConnection interrupted: {exc}", file=sys.stderr)
            continue
    print(file=sys.stderr)
    size = destination.stat().st_size if destination.exists() else 0
    if total and size < total:
        raise RuntimeError(f"Download incomplete: {size} of {total} bytes")


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--md5", default=MD5)
    parser.add_argument("--zip", type=Path, default=Path("data/MARIDA.zip"))
    parser.add_argument("--extract-to", type=Path, default=Path("data"))
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Delete any partial/corrupt archive and start over")
    args = parser.parse_args()

    if args.force and args.zip.exists():
        args.zip.unlink()

    for round_no in range(1, 4):
        # A partial download from an earlier interruption is resumed; a
        # wrong-sized or corrupt archive is restarted from scratch.
        download(args.url, args.zip)
        if not args.zip.exists():
            continue
        actual = md5sum(args.zip)
        if not args.md5 or actual == args.md5:
            print(f"Checksum OK ({actual})")
            break
        print(f"Checksum mismatch on round {round_no}: {actual} != {args.md5}",
              file=sys.stderr)
        args.zip.unlink(missing_ok=True)
    else:
        raise SystemExit("Could not download a valid MARIDA archive after 3 attempts")

    if not args.no_extract:
        args.extract_to.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip) as archive:
            archive.extractall(args.extract_to)
        print(f"Extracted to {args.extract_to}")


if __name__ == "__main__":
    main()
