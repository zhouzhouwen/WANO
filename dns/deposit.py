"""Pack the DNS files that WANO reads into a folder of their own, for sharing or archiving the DNS data: per flow
manifest.json, ic_p0.npz, Re<k>/sensors.npz at the training Re (k = 1, 3, 5, 7) and Re<k>/eval64.npy at the 9 Re,
1.04 GB per flow (15.6 GB for the 15 flows). The manifest is the one dns/postprocess.py wrote, with its file list
reduced to these files; every file is checked against its sha256 on the way.

    python dns/deposit.py --root data/dns --out deposit            # copies, 15.6 GB for the 15 flows
    python dns/deposit.py --root data/dns --out deposit --link     # symbolic links instead of copies
    python dns/deposit.py --root data/dns --out deposit --tar      # copies, plus one tar per flow for an archive

WANO reads the packed folder like the full data: WANO_DATA_DIR=deposit (the flows are in deposit/dns/<flow>/). With
--tar, <out>/upload/ holds <flow>.tar (uncompressed; each extracts to dns/<flow>/) and SHA256SUMS, the sha256 of every
tar and of every file the tars hold (`sha256sum -c SHA256SUMS` after extraction).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

from flows import FLOWS
from run_case import sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wano.cases.dns import WANO_FILES  # noqa: E402  (the files of one flow that WANO reads)


def pack(root: Path, out: Path, flow: str, link: bool = False) -> dict:
    """Copy (or link) the manifest and the 14 files of one flow to <out>/dns/<flow>/; returns the reduced file list."""
    src, dst = root / flow, out / "dns" / flow
    man = json.loads((src / "manifest.json").read_text())
    files = {}
    for rel in WANO_FILES:
        entry, p, q = man["files"][rel], src / rel, dst / rel
        if sha256(p) != entry["sha256"]:
            raise SystemExit(f"{flow}: {rel} does not match the sha256 of its manifest")
        q.parent.mkdir(parents=True, exist_ok=True)
        if q.exists() or q.is_symlink():
            q.unlink()
        if link:
            os.symlink(p.resolve(), q)
        else:
            shutil.copyfile(p, q)
            if sha256(q) != entry["sha256"]:
                raise SystemExit(f"{flow}: the copy of {rel} does not match the sha256 of its manifest")
        files[rel] = entry
    man["files"] = files
    (dst / "manifest.json").write_text(json.dumps(man, indent=1))
    return files


def _tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.mode = 0o755 if ti.isdir() else 0o644
    return ti


def make_tars(out: Path, flows) -> None:
    """One uncompressed tar per flow in <out>/upload/ (members dns/<flow>/...) and SHA256SUMS."""
    up = out / "upload"
    up.mkdir(parents=True, exist_ok=True)
    tars, members = [], []
    for flow in flows:
        rels = ["manifest.json"] + sorted(WANO_FILES)
        path = up / f"{flow}.tar"
        with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as tf:
            for d in sorted({str(Path("dns") / flow / r).rsplit("/", 1)[0] for r in rels}):
                tf.add(out / d, arcname=d, recursive=False, filter=_tarinfo)
            for rel in rels:
                name = f"dns/{flow}/{rel}"
                tf.add(out / name, arcname=name, recursive=False, filter=_tarinfo)
                members.append((sha256(out / name), name))
        tars.append((sha256(path), path.name))
        print(f"{path.name}: {path.stat().st_size:,} bytes", flush=True)
    (up / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for h, n in tars + sorted(members, key=lambda x: x[1])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="data root of the DNS (holding <flow>/manifest.json)")
    ap.add_argument("--out", type=Path, required=True, help="output folder; the flows go to <out>/dns/<flow>/")
    ap.add_argument("--flows", nargs="+", default=list(FLOWS), choices=list(FLOWS))
    ap.add_argument("--link", action="store_true", help="symbolic links to the files of --root instead of copies")
    ap.add_argument("--tar", action="store_true", help="also write <out>/upload/<flow>.tar and SHA256SUMS")
    a = ap.parse_args(argv)
    if a.tar and a.link:
        raise SystemExit("--tar needs copies (leave out --link)")
    for flow in a.flows:
        files = pack(a.root, a.out, flow, a.link)
        print(f"{flow}: {len(files)} files, {sum(e['bytes'] for e in files.values()) / 1e9:.2f} GB -> "
              f"{a.out / 'dns' / flow}", flush=True)
    if a.tar:
        make_tars(a.out, a.flows)


if __name__ == "__main__":
    main()
