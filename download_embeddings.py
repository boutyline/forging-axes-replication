#!/usr/bin/env python3
"""Rebuild the project's ``embeddings/`` folder from the OSF deposits.

Downloads the preprocessed embedding files from two public OSF projects into the
local ``embeddings/`` directory, recreating the layout the analyses expect:

    embeddings/
        gnews/      <- OSF project p8wv3 ("Preprocessed third-party embeddings")
        glove/
        fasttext/
        hathi59/    <- OSF project gvdct ("Our own embeddings")

Uses only the Python standard library, so it runs on Windows, macOS, and Linux
with no extra packages to install. It is safe to re-run: any file already
present with a matching MD5 checksum is skipped, so an interrupted download
simply resumes.

Usage:
    python rebuild_embeddings.py
"""
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.osf.io/v2"

# OSF project id -> subdirectory under embeddings/ in which to place its files.
# p8wv3 already contains gnews/ glove/ fasttext/, so it maps to the root.
# gvdct holds flat files (hathi59.db, README.md), so they go under hathi59/.
PROJECTS = {
    "p8wv3": "",
    "gvdct": "hathi59",
}

DEST_ROOT = Path(__file__).resolve().parent / "embeddings"
CHUNK = 1 << 20  # 1 MiB


def human(n):
    if n is None:
        return "?"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def api_get(url):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def iter_files(project_id):
    """Yield (relative_path, download_url, md5, size) for every file in a project."""
    pending = [f"{API}/nodes/{project_id}/files/osfstorage/"]
    while pending:
        url = pending.pop()
        while url:
            data = api_get(url)
            for item in data["data"]:
                a = item["attributes"]
                if a["kind"] == "folder":
                    pending.append(item["relationships"]["files"]["links"]["related"]["href"])
                else:
                    md5 = a.get("extra", {}).get("hashes", {}).get("md5")
                    rel = a["materialized_path"].lstrip("/")
                    yield rel, item["links"]["download"], md5, a.get("size")
            url = data["links"].get("next")


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, expected_md5, size):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / (dest.name + ".part")
    h = hashlib.md5()
    got = 0
    with urllib.request.urlopen(urllib.request.Request(url), timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)
            got += len(chunk)
            if size:
                sys.stdout.write(f"\r    {human(got)} / {human(size)} ({100 * got / size:5.1f}%)")
                sys.stdout.flush()
    if size:
        sys.stdout.write("\n")
    if expected_md5 and h.hexdigest() != expected_md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"checksum mismatch for {dest} (expected {expected_md5}, got {h.hexdigest()})"
        )
    tmp.replace(dest)


def main():
    print(f"Rebuilding {DEST_ROOT}\n")
    downloaded = skipped = 0
    for pid, subdir in PROJECTS.items():
        label = f"embeddings/{subdir}" if subdir else "embeddings"
        print(f"=== OSF project {pid} -> {label}/ ===")
        try:
            files = list(iter_files(pid))
        except urllib.error.HTTPError as e:
            sys.exit(
                f"ERROR: could not read project {pid} (HTTP {e.code}). "
                "Make sure the project is public."
            )
        except urllib.error.URLError as e:
            sys.exit(f"ERROR: network problem reaching OSF: {e.reason}")
        if not files:
            print("  (no files found)\n")
            continue
        for rel, url, md5, size in files:
            dest = DEST_ROOT / subdir / rel
            shown = f"{subdir}/{rel}" if subdir else rel
            if dest.exists() and md5 and md5_of(dest) == md5:
                print(f"  up-to-date: {shown}")
                skipped += 1
                continue
            print(f"  download:   {shown}  ({human(size)})")
            download(url, dest, md5, size)
            downloaded += 1
        print()
    print(f"Done. {downloaded} file(s) downloaded, {skipped} already present.")


if __name__ == "__main__":
    main()
