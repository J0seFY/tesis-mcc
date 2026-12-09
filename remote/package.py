"""Package the validated inputs and code; preserve relative links for Linux."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ["experimental","configs","tests","remote","PLAN.md","data/flame2-v1","data/cyclegan-domains-v1"]


def package(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        partial = Path(temp) / "transfer.tar.gz"
        checks = []
        with tarfile.open(partial,"w:gz",compresslevel=1) as bundle:
            for member in MEMBERS:
                root = ROOT / member
                for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
                    name = path.relative_to(ROOT).as_posix()
                    if "__pycache__" in path.parts or path.name.startswith(".") or not path.is_file():
                        continue
                    if path.is_symlink():
                        path.resolve(strict=True).relative_to(ROOT / "data")
                    bundle.add(path,arcname=name,recursive=False)
                    checks.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n")
            content = "".join(checks).encode()
            info = tarfile.TarInfo("SHA256SUMS")
            info.size = len(content)
            bundle.addfile(info,io.BytesIO(content))
        partial.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    package(parser.parse_args().output)
