"""Reassemble the review archive and check the published checkpoint hashes."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "checkpoints"


def restore():
    entries = (ROOT / "SHA256SUMS").read_text().splitlines()
    if len(entries) != 13:
        raise ValueError("Incomplete checkpoint manifest")
    for line in entries:
        expected, name = line.split()
        dest = (ROOT / name).resolve()
        if ROOT not in dest.parents or dest.suffix != ".pt":
            raise ValueError("Unexpected checkpoint path")
        if dest.exists():
            data = dest.read_bytes()
        else:
            parts = [dest.with_name(dest.name + f".part{i}.bin") for i in (1, 2)]
            if not all(p.is_file() for p in parts):
                raise FileNotFoundError(f"Missing checkpoint or archive parts for {name}")
            data = b"".join(p.read_bytes() for p in parts)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(data)
        print(f"OK  {name}")
    print("Verified 13 checkpoints. Run python reproduce.py verify next.")


if __name__ == "__main__":
    restore()
