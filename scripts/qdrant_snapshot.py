"""Export the vector database as Qdrant snapshots, or restore it from them, so a new machine
starts with it ready instead of re-embedding everything through seed.py.

Snapshots are Qdrant's portable format: unlike a copy of the storage directory, they restore
into another Qdrant version. One file per collection: <dir>/<collection>.snapshot.

Usage (needs QDRANT_URL; see docs/vector-database.md for running it inside the stack):
    python scripts/qdrant_snapshot.py export DIR
    python scripts/qdrant_snapshot.py import DIR
Import only fills collections that are missing or empty, so it never overwrites data. seed.py
runs the same import on every start when snapshots are mounted.
"""
import os
import sys
from pathlib import Path

import httpx

COLLECTIONS = ["museum_text", "clip"]

QDRANT_URL = os.environ["QDRANT_URL"].rstrip("/")
client = httpx.Client(base_url=QDRANT_URL, timeout=600)


def export(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in COLLECTIONS:
        snap = client.post(f"/collections/{name}/snapshots", params={"wait": "true"})
        snap.raise_for_status()
        snap_name = snap.json()["result"]["name"]
        dest = out_dir / f"{name}.snapshot"
        with client.stream("GET", f"/collections/{name}/snapshots/{snap_name}") as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        # The server keeps its own copy until told otherwise.
        client.delete(f"/collections/{name}/snapshots/{snap_name}").raise_for_status()
        print(f"exported {name} -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def count_points(name: str) -> int:
    """Points in a collection; 0 if it doesn't exist."""
    if not client.get(f"/collections/{name}/exists").json()["result"]["exists"]:
        return 0
    return client.post(f"/collections/{name}/points/count", json={"exact": True}).json()["result"]["count"]


def restore_collection(name: str, src: Path) -> None:
    # Empty counts as missing: the image service creates an empty `clip` on startup.
    if count_points(name):
        print(f"skipped {name}: collection already has data")
        return
    with open(src, "rb") as f:
        r = client.post(
            f"/collections/{name}/snapshots/upload",
            params={"priority": "snapshot", "wait": "true"},
            files={"snapshot": (src.name, f, "application/octet-stream")},
        )
    r.raise_for_status()
    print(f"imported {name} <- {src} ({count_points(name)} points)")


def restore(in_dir: Path):
    for name in COLLECTIONS:
        src = in_dir / f"{name}.snapshot"
        if not src.exists():
            sys.exit(f"missing {src}")
        restore_collection(name, src)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("export", "import"):
        sys.exit(__doc__)
    (export if sys.argv[1] == "export" else restore)(Path(sys.argv[2]))
