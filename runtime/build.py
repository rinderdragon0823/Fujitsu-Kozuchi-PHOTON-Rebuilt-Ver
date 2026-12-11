"""Build the Shino Engine CUDA worker and its memory-mapping helper."""
import argparse
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()
    engine = args.engine.resolve()
    llama = engine / "src/llama.cpp"
    libraries = engine / "bin-unlock-parallel"
    cuda = engine / "cuda/lib"
    output = root / "build"
    output.mkdir(exist_ok=True)
    for command in (
        ["g++", "-std=c++17", "-O2", "-I", str(llama / "include"),
         "-I", str(llama / "ggml/include"), "-I", str(llama / "vendor"),
         str(root / "src/probe.cpp"), "-L", str(libraries),
         f"-Wl,-rpath,{libraries}", f"-Wl,-rpath-link,{cuda}",
         "-lllama", "-lggml", "-lggml-base", "-o", str(output / "shino-engine-photon")],
        ["gcc", "-O2", "-fPIC", "-shared", str(root / "src/photon_mmap.c"),
         "-ldl", "-o", str(output / "shino-photon-mmap.so")],
    ):
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
