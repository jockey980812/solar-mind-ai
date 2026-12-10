"""Download the raw PVDAQ files for the configured systems.

Usage:
    python -m solarmind.data.download            # all systems
    python -m solarmind.data.download 2105       # one system
"""

import sys

import requests

from solarmind.config import PVDAQ_BASE_URL, RAW_DIR, SYSTEMS


def _remote_size(url: str) -> int | None:
    resp = requests.head(url, timeout=30)
    if resp.status_code != 200:
        return None
    return int(resp.headers.get("Content-Length", 0))


def download_file(url: str, dest) -> None:
    """Stream a file to disk, skipping it if an identical-size copy already exists."""
    size = _remote_size(url)
    if size is None:
        print(f"  ! not found: {url}")
        return
    if dest.exists() and dest.stat().st_size == size:
        print(f"  = {dest.name} (already downloaded)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    print(f"  + {dest.name} ({size / 1e6:.1f} MB)")


def download_system(system_id: int) -> None:
    cfg = SYSTEMS[system_id]
    print(f"System {system_id} - {cfg['name']}")
    root = f"{PVDAQ_BASE_URL}/{system_id}_OEDI"
    out = RAW_DIR / str(system_id)
    download_file(f"{root}/metadata/{cfg['metadata']}", out / cfg["metadata"])
    for name in cfg["files"]:
        download_file(f"{root}/data/{name}", out / name)


def main(argv: list[str]) -> None:
    ids = [int(a) for a in argv] or list(SYSTEMS)
    for system_id in ids:
        download_system(system_id)


if __name__ == "__main__":
    main(sys.argv[1:])
