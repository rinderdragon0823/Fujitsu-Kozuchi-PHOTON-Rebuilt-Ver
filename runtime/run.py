"""Serve JSON Lines requests with the Shino Engine CUDA worker for Inkling."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--worker", "--probe", dest="worker", type=Path,
                        default=ROOT / "build/shino-engine-photon")
    parser.add_argument("--shim", type=Path, default=ROOT / "build/shino-photon-mmap.so")
    parser.add_argument("--cache", type=Path, default=Path(".photon/bundles"))
    args = parser.parse_args()

    from bundle import resolve

    try:
        if args.bundle.suffix.lower() != ".photon":
            raise ValueError("expected a .photon bundle")
        expected = json.loads((ROOT / "inkling-profile.json").read_text())
        model = resolve(args.bundle, args.cache)
        for section in ("source", "hierarchy"):
            for key, value in expected[section].items():
                if model[section].get(key) != value:
                    raise ValueError(f"Inkling bundle does not match the runtime profile: {section}.{key}")
        config = {**expected, "source": model["source"], "hierarchy": model["hierarchy"]}
        engine = args.engine.resolve()
        libraries = [engine / "bin-unlock-parallel", engine / "cuda/lib"]
        env = {**os.environ, "LD_LIBRARY_PATH": ":".join(map(str, libraries)),
               "LD_PRELOAD": str(args.shim.resolve(strict=True))}
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.json"
            manifest.write_text(json.dumps(config) + "\n")
            return subprocess.run([args.worker.resolve(strict=True), manifest], env=env).returncode
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"shino-engine runtime: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
