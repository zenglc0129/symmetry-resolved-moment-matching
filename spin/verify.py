"""Verify the Figure 1(a) variances and the spectra in Section S11."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from fractions import Fraction
import json
from math import comb, pi
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from jacobi_exact import evaluate
from sampling import MODES, SIZES, TIMES, WIDTHS, moment_law, read_table, sample_key, simulate

HERE = Path(__file__).resolve().parent
EXACT = HERE.parent/"data/raw/exact_moments.json"


def tsv(path):
    with path.open("r", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def graph(L):
    """Connected components of the periodic half-filled spin exchange graph."""
    unseen = {w for w in range(1 << L) if w.bit_count() == L//2}
    blocks = {}
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        group = [start]
        for w in group:
            bit = [(w >> i) & 1 for i in range(L)]
            for i in range(L):
                j = (i+1) % L
                if bit[i] != bit[j] and bit[i-1] == bit[(i+2) % L]:
                    v = w ^ (1 << i) ^ (1 << j)
                    if v in unseen:
                        unseen.remove(v)
                        group.append(v)
        blocks[start] = sorted(group)
    return blocks


def check_moments():
    table = tsv(HERE/"component_table.tsv")
    components = json.loads((HERE/"components.json").read_bytes())
    assert [r["L"] for r in components] == list(SIZES)
    systems, computed = {}, []
    for r in components:
        L = r["L"]
        sub = [entry for entry in table if int(entry["L"]) == L]
        row, members = read_table(r, sub)
        assert members == graph(L) and r["d"] == comb(L, L//2)
        systems[L] = row, members
        for mode in MODES[:3]:
            # Use explicit shifted-polynomial coefficients and independently check
            # the monic recurrence with the circular law for self-flip blocks.
            result = evaluate(sub, mode)
            alternative = moment_law(row, mode)
            assert all(value == alternative[key] for key, value in result.items()), (L, mode)
            computed.append(dict(L=L, mode=mode, **result))
    assert len(computed) == 12 and computed == json.loads(EXACT.read_bytes())
    print("Exact agreement for 12 floors, 48 means and 192 covariance entries.")
    for r in computed:
        print(r["L"], r["mode"], "variance", r["covariance"][0][0])
    return systems, computed


def count_arc(phi, width):
    """Independent signed-angle grouping, with a fixed first point per bin."""
    radius = np.abs(phi)
    plus = radius <= width/2
    minus = pi-radius <= width/2
    remaining = phi[~(plus | minus)]
    counts = []
    for side in (remaining[remaining > 0], remaining[remaining < 0]):
        values = np.sort(side)
        i = 0
        while i < len(values):
            j = int(np.searchsorted(values, values[i]+width, side="right"))
            counts.append(j-i)
            i = j
    u, v = int(plus.sum()), int(minus.sum())
    assert u+v+sum(counts) == len(phi)
    return u, v, u*u+v*v+sum(k*k for k in counts), {str(k): c for k, c in Counter(counts).items()}


def check_archive(folder, moments):
    draws = tsv(folder/"d2_draws.tsv")
    floors = {(r["L"], r["mode"]): r["dR_min"] for r in moments}
    expected = [(L, mode, j) for L in SIZES for mode in MODES
                for j in range(len(TIMES) if mode == "fixed_H" else SIZES[L])]
    assert len(draws) == len(expected) == 2428
    seen = set()
    drift = [0]*3
    peak = 0.
    with np.load(folder/"d2_phases.npz", allow_pickle=False) as archive:
        assert set(archive.files) == {f"L{L}_{mode}" for L in SIZES for mode in MODES}
        blocks = {key: archive[key] for key in archive.files}
    for L in SIZES:
        for mode in MODES:
            arr = blocks[f"L{L}_{mode}"]
            count = len(TIMES) if mode == "fixed_H" else SIZES[L]
            assert arr.shape == (count, comb(L, L//2)) and arr.dtype == np.float64
            assert np.isfinite(arr).all() and np.max(abs(arr)) <= pi
    for row, (L, mode, j) in zip(draws, expected, strict=True):
        assert (int(row["L"]), row["mode"], int(row["sample"])) == (L, mode, j)
        seed, t = sample_key(L, mode, j)
        if t is None:
            assert row["t"] == "" and int(row["seed"]) == seed and seed not in seen
            seen.add(seed)
        else:
            assert row["seed"] == "" and float(row["t"]) == t
        phi = blocks[f"L{L}_{mode}"][j]
        values = np.mean(np.exp(1j*np.arange(1, 5)[:, None]*phi), axis=1)
        recorded = [float(row[f"m{k}"]) for k in range(1, 5)]
        peak = max(peak, float(np.max(abs(values-recorded))))
        for key in ("u_unitarity", "w_unitarity", "probe_flip_anticommutator", "eigenvalue_radius",
                    "trace_phase", "trace_imag", "folded_block_error", "control_self_det_error"):
            assert 0 <= float(row[key]) < 2.e-10
        if mode in ("algebra", "fixed_H"):
            assert max(float(row[key]) for key in ("flip_commutator", "algebra_commutator")) < 2.e-10
        if L == 6 and mode == "fixed_H":
            assert values[1].real >= .1-1.e-11
        for k, width in enumerate(WIDTHS):
            u, v, dR, hist = count_arc(phi, width)
            assert [u, v, dR] == [int(row[f"{name}_{width}"]) for name in ("up", "vm", "dR")]
            assert hist == json.loads(row[f"hist_{width}"])
            if seed is not None:
                floor = floors[L, mode]
                assert dR >= floor
                drift[k] += int(dR != floor)
    assert len(seen) == 2400 and drift == [0, 0, 21] and peak < 1.e-11
    print("Checked 2,400 reference draws and 28 fixed-time spectra. Maximum trace error", peak)
    print("Reference draws outside the predicted floor at the three widths", drift)
    return draws, blocks


def compare_runs(saved, rerun, layouts):
    old_rows, old = saved
    new_rows, new = rerun
    max_field = max_arc = 0.
    for a, b in zip(old_rows, new_rows, strict=True):
        assert a.keys() == b.keys()
        for field in a:
            if field.startswith("hist_"):
                assert json.loads(a[field]) == json.loads(b[field])
            elif not a[field] or field in ("L","mode","sample","seed","t") or field.startswith(("up_","vm_","dR_")):
                assert a[field] == b[field]
            else:
                x, y = float(a[field]), float(b[field])
                assert abs(x-y) < 2.e-10, (field, x, y)
                max_field = max(max_field, abs(x-y))
    for L, layout in layouts.items():
        for mode in MODES:
            key = f"L{L}_{mode}"
            for part in layout:
                start = part["offset"]
                block = slice(start, start+len(part["words"]))
                # Cut each circle in its widest empty arc to avoid a branch-cut
                # mismatch when the eigensolver represents -1 by either sign of pi.
                a = np.sort(old[key][:, block], axis=1)
                b = new[key][:, block]
                gaps = np.diff(a, axis=1, append=a[:, :1]+2*pi)
                i = np.argmax(gaps, axis=1)
                j = np.arange(len(i))
                cut = (a[j, i]+gaps[j, i]/2)[:, None]
                x, y = [np.sort(np.mod(arr-cut, 2*pi), axis=1) for arr in (a, b)]
                max_arc = max(max_arc, float(np.max(abs(x-y))))
    assert max_arc < 2.e-10
    print("Full replay agrees. Maximum scalar discrepancy", max_field, "maximum phase gap", max_arc)


@contextmanager
def fresh_output(directory):
    if directory is None:
        with TemporaryDirectory(prefix="spin_replay_") as tmp:
            yield Path(tmp)
    else:
        directory.mkdir(parents=True, exist_ok=False)
        yield directory


def save_moments(folder, rows):
    with (folder/"exact_moments.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
    with (folder/"reference.tsv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["L", "mode", "dR", "m1", "var_exact", "var_m1"])
        for row in rows:
            var = row["covariance"][0][0]
            writer.writerow([row["L"], row["mode"], row["dR_min"], row["mean"][0], var, float(Fraction(var))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", nargs="?", const=True, type=Path, metavar="NEW_DIRECTORY",
                        help="rerun all spectra, optionally retaining them in a new directory")
    parser.add_argument("--out", type=Path, help="retain full results in a new directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without optimization so all checks remain active.")
    if args.out is not None and args.full is not True:
        parser.error("Use --out only with a bare --full.")
    target = args.out if args.full is True else args.full
    if target is not None and target.exists():
        parser.error("The output directory must be new.")
    systems, moments = check_moments()
    saved = check_archive(HERE, moments)
    if args.full is not None:
        with fresh_output(target) as out:
            save_moments(out, moments)
            layouts = simulate(systems, out)
            with (out/"phase_layout.json").open("x", encoding="utf8", newline="\n") as f:
                json.dump(layouts, f, indent=2)
                f.write("\n")
            compare_runs(saved, check_archive(out, moments), layouts)


if __name__ == "__main__":
    main()
