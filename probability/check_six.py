"""Reproduce the six-site Table S1, leading constants and Figure 1(b) intervals."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from math import pi, sqrt
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.special import beta, roots_jacobi, roots_legendre
from scipy.stats import binomtest

BASE = Path(__file__).resolve().parents[1]
ACTIVE = (1/4, 5/16, 3/8, 7/16, 1/2, 5/8, 3/4, 7/8, 1.)
INTEGRATE = (1/4, 1/8, 1/32, 1/128, 1/512)
ORDERS = (4, 6, 8, 10)
K_SEP = 243/(4*pi**4)
K_POOL = 2304*sqrt(2)/(35*pi**4)


def dump_table(folder, name, rows):
    with (folder/name).open("x", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recount():
    summary = json.loads((BASE/"data/raw/obs6/summary.json").read_bytes())
    with (BASE/"data/derived/obs6.tsv").open(encoding="utf8") as handle:
        published = {(float(r["epsilon"]), r["event"]): r
                     for r in csv.DictReader(handle, delimiter="\t")}
    assert len(published) == 27 and len(summary["events"]) == 9
    raw = np.load(BASE/"data/raw/obs6/trace_pairs.npy", allow_pickle=False)
    draws, batch, seed = 131072, 2048, 467131029
    assert raw.shape == (draws, 2, 2) and raw.dtype == np.float64 and np.isfinite(raw).all()
    assert (summary["draws"], summary["batch"], summary["seed"]) == (draws, batch, seed)
    assert summary["raw_sha256"] == hashlib.sha256((BASE/"data/raw/obs6/trace_pairs.npy").read_bytes()).hexdigest()
    # A text checkout may have converted line endings since sample generation.
    code = (BASE/"code/obs6.py").read_bytes().replace(b"\r\n", b"\n")
    assert summary["script_sha256"] in {hashlib.sha256(x).hexdigest() for x in (code, code.replace(b"\n", b"\r\n"))}
    # Reproduce the identical RNG stream. Re-evaluate the two moments with
    # separately contracted entries, without accessing any historic functions.
    rng = np.random.Generator(np.random.PCG64(seed))
    replayed = np.empty_like(raw)
    defect = 0.
    for start in range(0, draws, batch):
        x = rng.standard_normal((2, batch, 2, 3, 3))
        q, r = np.linalg.qr((x[0]+1j*x[1])/sqrt(2))
        diag = np.diagonal(r, axis1=-2, axis2=-1)
        assert np.all(abs(diag) > 0)
        q *= (diag/np.abs(diag))[..., None, :]
        defect = max(defect, float(np.max(np.abs(q @ q.conj().swapaxes(-2, -1)-np.eye(3)))))
        replayed[start:start+batch, :, 0] = np.einsum("...ii->...", q).real/3
        replayed[start:start+batch, :, 1] = np.einsum("...ij,...ji->...", q, q).real/3
    max_error = float(np.max(np.abs(replayed-raw)))
    assert max_error < 1.e-13 and defect < 1.e-13

    def indicators(array, eps):
        first, second = array[:, :, 0], array[:, :, 1]
        sep = ((abs(first) <= eps) & (abs(1+second) <= eps)).all(axis=1)
        pool = ((abs(first.sum(axis=1)) <= 2*eps) &
                (abs(2+second.sum(axis=1)) <= 2*eps))
        assert not np.any(sep & ~pool)
        return {"separate": sep, "pooled": pool, "pooled_only": pool & ~sep}

    result = []
    max_ci = 0.
    previous = None
    for eps, src in zip(ACTIVE, summary["events"], strict=True):
        assert src["eps_active"] == eps and abs(src["eps_physical"]-3*eps/5) < 2.e-16
        masks, other = indicators(raw, eps), indicators(replayed, eps)
        for key, mask in masks.items():
            assert np.array_equal(mask, other[key])
            if previous is not None and key != "pooled_only":
                assert not np.any(previous[key] & ~mask)
            hits = int(mask.sum())
            row = published[eps, key]
            assert hits == src[key]["hits"] == int(row["hits"]) and int(row["draws"]) == draws
            assert abs(float(row["full_delta"])-3*eps/5) < 2.e-16
            assert hits/draws == src[key]["frequency"] == float(row["frequency"])
            ci = binomtest(hits, draws).proportion_ci(confidence_level=.95, method="wilson")
            for pair in [src[key]["Wilson95"], (float(row["low"]), float(row["high"]))]:
                max_ci = max(max_ci, abs(ci.low-pair[0]), abs(ci.high-pair[1]))
            result.append(dict(epsilon=eps, physical_delta=3*eps/5, event=key, draws=draws,
                               hits=hits, frequency=hits/draws, low=float(ci.low), high=float(ci.high)))
        previous = masks
    assert max_ci < 1.e-14
    return result, dict(draws=draws, batch=batch, seed=seed, bit_generator="PCG64",
                        maximum_unitarity_defect=defect, maximum_trace_difference=max_error,
                        largest_Wilson_endpoint_difference=float(max_ci), identical_masks=len(result))


def basis(blocks):
    """Orthonormal columns in the hyperplane, starting with the pair contrasts."""
    n = 3*blocks
    vectors = []
    for local in (np.array([1., -1., 0.])/sqrt(2), np.array([1., 1., -2.])/sqrt(6)):
        for b in range(blocks):
            col = np.zeros(n)
            col[3*b:3*b+3] = local
            vectors.append(col)
    if blocks == 2:
        vectors.append(np.repeat([1., -1.], 3)/sqrt(6))
    matrix = np.array(vectors).T
    assert np.max(abs(matrix.T @ matrix-np.eye(n-1))) < 1.e-15
    assert np.max(abs(matrix.sum(axis=0))) < 1.e-15
    return matrix


def ball_rule(blocks, order):
    """Uniform ball reweighted by the squared pair coordinates, including mass."""
    n = 3*blocks
    d = n-1
    residual = 1.
    weights = 1.
    mass = 1.
    coords = []
    for i in range(d):
        # The unscaled coordinate t_i contributes (1-t_i^2)^a t_i^(2b).
        # The b=1 coordinates reverse the ordering of an arcsine pair.
        b = int(i < blocks)
        a = (d-i-1)/2+max(0, blocks-i-1)
        if b:
            point, dw = roots_jacobi(order, a, .5)
            t = np.sqrt((1+point)/2)
            dw = dw/2**(a+1.5)
        else:
            t, dw = roots_jacobi(2*order, a, a)
        z = np.sum(dw)
        assert abs(z/beta(b+.5, a+1)-1) < 2.e-14
        mass *= z
        shape = [1]*d
        shape[i] = -1
        weights = weights*(dw/z).reshape(shape)
        t = t.reshape(shape)
        coords.append(residual*t)
        residual = residual*np.sqrt(1-t*t)
    mat = basis(blocks)
    shifts = [sum(a*v for a, v in zip(row, coords) if a != 0.) for row in mat]
    # J2 normalizer from 2! times the arcsine 2-by-2 moment determinant.
    j2 = 2*(beta(.5,.5)*beta(2.5,.5)-beta(1.5,.5)**2)
    j1 = beta(1.5,1.5)
    leading = (2/(j1*j2))**blocks*sqrt(n)*(n/8)**(d/2+blocks)*2**blocks*mass
    return shifts, weights, float(leading)


def normalized(epsilon, blocks, order, rule):
    """Integrate the full finite-epsilon density, retaining the moving ball radius."""
    shifts, weights, leading = rule
    n = 3*blocks
    power = (n-1)/2+blocks
    assert n*epsilon/2 < 1 and 2*epsilon < 1
    u, du = roots_legendre(2*(order+2))
    total = 0.
    # Reflection in all coordinates makes the integrated centroid dependence even.
    for t, dw in zip(u[u > 0], du[u > 0]):
        factor = 1-2*epsilon*t*t
        centroid = epsilon*t/2
        scale = sqrt(epsilon*n/8*factor)
        op = [1-4*(centroid+scale*v)**2 for v in shifts]
        product = 1.
        for j in range(0, n, 3):
            product = product*(op[j+2]/(op[j]*op[j+1]))
        total += dw*factor**power*np.sum(weights*np.sqrt(product))
    # Exact arithmetic bound for cubature error. Floating-point roundoff is separate.
    rho = n*epsilon/2
    tail = rho**(2*order)/(1-rho)
    if blocks == 2:
        tail /= 1-2*epsilon/rho  # Include the half-integral centroid exponent.
    err = 2*tail
    if blocks == 1:
        return (leading*total)**2/K_SEP, err*(2*abs(total)+err)*leading**2/K_SEP
    return leading*total/K_POOL, err*leading/K_POOL


def integrate():
    results = []
    constants = []
    for blocks in (1, 2):
        event = "separate" if blocks == 1 else "pooled"
        scale = K_SEP if blocks == 1 else K_POOL
        exponent = 6 if blocks == 1 else 5.5
        previous = {}
        for order in ORDERS:
            rule = ball_rule(blocks, order)
            constant = rule[2]**2 if blocks == 1 else rule[2]
            assert abs(constant/scale-1) < 3.e-14
            constants.append(dict(event=event, order=order, angular_mass_leading=constant,
                                  target=scale, relative_gap=abs(constant/scale-1)))
            for eps in INTEGRATE:
                ratio, bound = normalized(eps, blocks, order, rule)
                diff = abs(ratio-previous[eps]) if eps in previous else None
                results.append(dict(event=event, epsilon=eps, physical_delta=3*eps/5, order=order,
                                    centroid_order=2*(order+2), signed_order=2*order, power=exponent,
                                    leading=scale, probability=float(ratio*scale*eps**exponent),
                                    ratio=float(ratio), absolute_change=None if diff is None else float(diff),
                                    ideal_arithmetic_cubature_bound=float(bound)))
                previous[eps] = ratio
    return results, constants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="new output directory")
    parser.add_argument("--out", type=Path, help="alternative spelling of the output directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without optimization so validation checks remain active.")
    if (args.directory is None) == (args.out is None):
        parser.error("Specify one new output directory, positionally or with --out.")
    out = args.out if args.out is not None else args.directory
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("The output directory already exists. Choose a new directory.")

    observed, diagnostics = recount()
    results, constants = integrate()
    table = []
    last = [r for r in results if r["order"] == ORDERS[-1]]
    assert len(last) == 2*len(INTEGRATE)
    diagnostics["maximum_leading_relative_gap"] = max(r["relative_gap"] for r in constants)
    diagnostics["maximum_final_absolute_change"] = max(r["absolute_change"] for r in last)
    for eps in INTEGRATE:
        row = {"epsilon": f"1/{round(1/eps)}"}
        for name in ("separate", "pooled"):
            trial, = [r for r in last if r["event"] == name and r["epsilon"] == eps]
            assert trial["absolute_change"] < 1.e-7
            row[name+"_ratio"] = f'{trial["ratio"]:.6f}'
            if eps == .25:
                sample, = [r for r in observed if r["event"] == name and r["epsilon"] == eps]
                inside = sample["low"] <= trial["probability"] <= sample["high"]
                diagnostics[name+"_inside_Wilson_at_quarter"] = inside
                assert inside
        table.append(row)
    dump_table(out, "table_s1.tsv", table)
    dump_table(out, "wilson.tsv", observed)
    dump_table(out, "constants.tsv", constants)
    dump_table(out, "integrals.tsv", results)
    with (out/"checks.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(diagnostics, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Table S1 reproduced at five tolerances. All 27 event masks and Wilson intervals checked.")
    print("Largest absolute change at the final refinement", diagnostics["maximum_final_absolute_change"])


if __name__ == "__main__":
    main()
