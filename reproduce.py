"""Check the archived results and regenerate the paper figures without touching inputs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_manifest():
    records = (ROOT / "MANIFEST.sha256").read_text(encoding="utf8").splitlines()
    for entry in records:
        expected, name = entry.split("  ", 1)
        assert digest(ROOT / name) == expected, name
    print(f"Verified {len(records)} SHA-256 checksums.", flush=True)


def reproduce(out, full):
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(out / "mpl"),
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    results = {"full": full, "python": sys.version.split()[0], "seconds": {}}

    def run(script, *args):
        start = monotonic()
        print(f"\nRunning {script}", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)],
                       check=True, cwd=ROOT, env=env)
        results["seconds"][script] = round(monotonic() - start, 3)

    run("certificates/six/verify.py")
    run("certificates/physical/verify.py")
    run("spin/verify.py", *(["--full", "--out", out / "spin"] if full else []))
    if full:
        run("code/replay_core.py", "--report", out / "numerical_replay.json")
        run("probability/check_six.py", "--out", out / "probability")
        table = Path("probability/table_s1.tsv")
        assert (out / table).read_text("utf8") == (ROOT / "probability/results" / table.name).read_text("utf8")
        print("All ten ratios agree at the reported precision.", flush=True)
    run("code/export_series.py", "--out", out / "series")
    for stem in ("reference", "obs6", "singular"):
        name = stem + ".tsv"
        assert (out / "series" / name).read_text("utf8") == (ROOT / "data/derived" / name).read_text("utf8"), name
    print("All three plotting tables match the archived series.", flush=True)
    run("code/paper_figures.py", out / "figures")
    from PIL import Image
    results["png_byte_match"] = {}
    for name in ("reference.png", "singular.png", "contact.png"):
        ref, new = ROOT / "figures" / name, out / "figures" / name
        with Image.open(new) as image, Image.open(ref) as base:
            assert image.size == base.size and image.convert("L").getextrema()[0] < 128
            image.load()
        results["png_byte_match"][name] = digest(ref) == digest(new)
    print("PNG byte matches (renderer dependent)", results["png_byte_match"])
    (out / "report.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print("All required checks passed.", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O and unset PYTHONOPTIMIZE.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="regenerate the numerical samples and integrals")
    parser.add_argument("--out", type=Path, help="retain reports and plots in a new directory")
    args = parser.parse_args()
    verify_manifest()
    if args.out is None:
        with TemporaryDirectory(prefix="moment_matching_") as path:
            reproduce(Path(path).resolve(), args.full)
    else:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        reproduce(out, args.full)


if __name__ == "__main__":
    main()
