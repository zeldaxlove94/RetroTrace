"""Download public PaRoutes n5 files and verify the paper's exact asset hashes."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

FILES = {
    "n5-targets.txt": ("targets_n5.txt", "dd5d37e63ec05c3d72fee14607e4bd90d0ccc4eedf38129cd69dab3e5bdb0e56"),
    "n5-stock.txt": ("stock_n5.txt", "199ec2d9fad0638c3ae53f2ea091dcd6bf9207a938b12ae1aa9429c37dd097af"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/external/paroutes"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in FILES.items():
        path = args.output_dir / name
        if path.exists():
            body = path.read_bytes()
        else:
            url = f"https://zenodo.org/records/7341155/files/{remote}?download=1"
            with urllib.request.urlopen(url, timeout=90) as response:
                body = response.read()
        if hashlib.sha256(body).hexdigest() != expected:
            raise RuntimeError(f"Asset hash mismatch: {name}; existing files were not overwritten")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(body)
        print(f"VERIFIED {name}: {expected}")


if __name__ == "__main__":
    main()
