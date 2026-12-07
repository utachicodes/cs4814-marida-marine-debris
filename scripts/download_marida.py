#!/usr/bin/env python3
"""Download and extract the MARIDA dataset from Zenodo (with resume + md5)."""

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/5151941/files/MARIDA.zip?download=1"
MD5 = "9bf32266f6e3711c9dfa3699b856c76f"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = destination.stat().st_size if destination.exists() else 0
    headers = {"User-Agent": "cs4814-marida/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=120)
    except urllib.error.HTTPError as err:
        if err.code == 416:  # range starts at end of file: already complete
            return
        raise
    with response:
        if existing and response.status != 206:
            # Server ignored the Range header and is sending the whole file;
            # appending it would corrupt the archive, so start over.
            existing = 0
        total = int(response.headers.get("Content-Length", 0)) + existing
        mode = "ab" if existing else "wb"
        with destination.open(mode) as out:
            done = existing
            while chunk := response.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\rDownloading: {done / 1e6:.1f} / {total / 1e6:.1f} MB",
                          end="", flush=True, file=sys.stderr)
    print(file=sys.stderr)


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
    args = parser.parse_args()

    if not args.zip.exists() or not zipfile.is_zipfile(args.zip):
        download(args.url, args.zip)  # fresh download, or resume a partial one
    actual = md5sum(args.zip)
    if args.md5 and actual != args.md5:
        raise SystemExit(f"Checksum mismatch: {actual} != {args.md5}. "
                         "Delete the archive and retry.")
    print(f"Checksum OK ({actual})")

    if not args.no_extract:
        args.extract_to.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip) as archive:
            archive.extractall(args.extract_to)
        print(f"Extracted to {args.extract_to}")


if __name__ == "__main__":
    main()
