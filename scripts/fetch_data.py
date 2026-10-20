"""Download the open datasets used in the project into ``data/raw/<ID>/``.

Downloaded files are treated as untrusted data: every dataset gets its own
directory, nothing downloaded is executed, archives are extracted only after
checking that every member stays inside the target directory, and a SHA-256
manifest (``SHA256SUMS``) is written next to the files.

Usage::

    python -I scripts/fetch_data.py            # all datasets that can be fetched
    python -I scripts/fetch_data.py D1         # a single dataset

D3 cannot be fetched by script: download it by hand into ``data/raw/D3/`` first
(``data/SOURCES.md``); ``fetch_data.py D3`` then extracts and checksums it.
Provenance, licences and citations are documented in ``data/SOURCES.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
USER_AGENT = "elyzer-fetch/0.1 (course project; contact via repository)"

# D1: FEMTO-ST PEM stack data as archived in the Zenodo release
# doi:10.5281/zenodo.23079142 (GitHub tag v1.0.0), licence CC BY 4.0.
D1_BASE = (
    "https://raw.githubusercontent.com/ZhiwenCHEN-66/"
    "PEMWE-Temperature-Dependent-Hydration/v1.0.0/experiment_data/FEMTO_ST/"
)
D1_FILES = (
    "Polarization_DataPoint_End10Mean.xlsx",
    "EIS_Polarization_DataPoint_End10Mean.xlsx",
    "Polarization_Data.xlsx",
)

MENDELEY_FILES = (
    "https://data.mendeley.com/public-api/datasets/{id}/files?folder_id=root&version={version}"
)

# D7: author manuscript of Zuo et al., Applied Energy 386 (2025) 125543, from the FEMTO-ST publication server; its
# vector figures 7 and 8 are read by scripts/digitize_zuo.py
D7_URL = "https://publiweb.femto-st.fr/tntnet/entries/21335/documents/author/data"
D7_FILE = "Zuo2025_manuscript.pdf"


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=120)


def download(url: str, dest: Path) -> Path:
    """Stream ``url`` to ``dest`` (skipped if the file already exists)."""
    if dest.exists():
        print(f"  exists, skipped: {dest.relative_to(ROOT)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with _open(url) as response, open(tmp, "wb") as fh:
        while chunk := response.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    print(f"  downloaded: {dest.relative_to(ROOT)} ({dest.stat().st_size:,} B)")
    return dest


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(directory: Path) -> None:
    """Write ``SHA256SUMS`` for every file below ``directory``."""
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha256(p)}  {p.relative_to(directory).as_posix()}" for p in files]
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  manifest: {(directory / 'SHA256SUMS').relative_to(ROOT)} ({len(files)} files)")


def safe_extract(archive: Path, dest: Path, strip_top: bool = False) -> None:
    """Extract a zip archive, refusing members that would land outside ``dest``.

    ``strip_top`` drops the archive's single top-level folder (D3 wraps everything in
    a folder name of ~170 characters, too long for many Windows tools).
    """
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        if strip_top:
            tops = {m.filename.split("/", 1)[0] for m in members}
            if len(tops) != 1:
                raise RuntimeError(f"{archive.name}: expected one top-level folder, found {len(tops)}")
            prefix = tops.pop() + "/"
            members = [m for m in members if m.filename != prefix]
            for m in members:  # zipfile checks the local header against orig_filename
                m.filename = m.filename.removeprefix(prefix)
        for member in members:
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise RuntimeError(f"unsafe path in {archive.name}: {member.filename!r}")
        zf.extractall(dest, members=members)
    print(f"  extracted: {archive.name} -> {dest.relative_to(ROOT)}")


def fetch_d1() -> None:
    target = RAW / "D1"
    for name in D1_FILES:
        download(D1_BASE + name, target / name)
    write_manifest(target)


def fetch_d7() -> None:
    target = RAW / "D7"
    path = download(D7_URL, target / D7_FILE)
    if path.read_bytes()[:5] != b"%PDF-":
        raise RuntimeError(f"{path.relative_to(ROOT)} is not a PDF")
    write_manifest(target)


def fetch_mendeley(dataset_id: str, version: int, target: Path) -> None:
    with _open(MENDELEY_FILES.format(id=dataset_id, version=version)) as response:
        files = json.load(response)
    if not files:
        raise RuntimeError(
            f"Mendeley API lists no files for {dataset_id} v{version}; "
            "download it manually from the dataset page (see data/SOURCES.md)"
        )
    for entry in files:
        url = entry["content_details"]["download_url"]
        path = download(url, target / entry["filename"])
        if path.suffix.lower() == ".zip":
            safe_extract(path, target / "extracted")
    write_manifest(target)


def register_manual(target: Path) -> None:
    """Extract the archives downloaded by hand into ``target`` and checksum them."""
    archives = sorted(target.glob("*.zip"))
    if not archives:
        raise RuntimeError(
            f"no archive in {target.relative_to(ROOT)}; download it by hand (see data/SOURCES.md)"
        )
    for archive in archives:
        safe_extract(archive, target / "extracted", strip_top=True)
    write_manifest(target)


DATASETS = {
    "D1": fetch_d1,
    "D2": lambda: fetch_mendeley("93jz2rgy4d", 1, RAW / "D2"),
    # the Mendeley API lists no files for D3 (doi:10.17632/tthzg5wf2f.1)
    "D3": lambda: register_manual(RAW / "D3"),
    "D7": fetch_d7,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="*", default=list(DATASETS), help="dataset IDs")
    args = parser.parse_args(argv)
    failures = 0
    for dataset in args.datasets:
        print(f"[{dataset}]")
        try:
            DATASETS[dataset]()
        except Exception as exc:  # report and continue with the remaining datasets
            failures += 1
            print(f"  FAILED: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
