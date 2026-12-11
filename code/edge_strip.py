"""Local strip only. Compare a resonant hard-edge triple and a regular control, N=2."""
from itertools import combinations, product
from math import ceil, log, pi, sqrt
from pathlib import Path
import json
import numpy as np
import sys
from scipy.special import roots_legendre
from functools import lru_cache

@lru_cache(None)
def unit(order):
    x,w = roots_legendre(order)
    return (x+1)/2,w/2


def gl(order,a,b):
    x,w = unit(order)
    return a+(b-a)*x,(b-a)*w





LEAD = 7056/(pi**3*sqrt(28))


def densities(y, g):
    """Labelled x density divided by g^(3/2) at x=g*y. All roots are positive."""
    v = [1-g*r for r in y]
    r = [yi*vi for yi, vi in zip(y, v)]
    pairs = list(combinations(range(3), 2))
    jacobi = sum((y[i]-y[j])**2*np.sqrt(r[3-i-j]/(r[i]*r[j])) for i, j in pairs)
    signed = 0.
    for sj, sk in product((-1, 1), repeat=2):
        signs = (1, sj, sk)
        term = 1.
        for i, j in pairs:
            # Angular difference, chord^2 / (4 g).
            term = term*(signs[i]*np.sqrt(y[i]*v[j])-signs[j]*np.sqrt(y[j]*v[i]))**2
        signed += term
    return 8*signed/(3*pi**3*np.sqrt(r[0]*r[1]*r[2])), 32*jacobi/(3*pi**3)


def integrate(template, k, order):
    S0 = sum(template)
    gap = 2*sum(x*x for x in template)-S0*S0
    g, w1, w2 = (2.**(-k*num/5) for num in (2, 3, 1))
    al, aw = gl(order, -1.5, 1.5)
    bl, bw = gl(order, -.375, .375)
    a, b = al[:, None, None], bl[None, :, None]
    S = S0+w1*a
    # Q = sum_i y_i^2. Evaluate 2Q-S^2 before rounding the large center.
    offset = gap+2*w2*(a+b)-w1*a*(2*S0+w1*a)
    nbox = ceil(-log(w2)/3)
    edges = np.linspace(log(w2), 0., nbox+1)
    answer = np.zeros(2)
    for lo, hi in zip(edges, edges[1:]):
        lv, lw = gl(order, lo, hi)
        t = np.exp(lv)[None, None, :]
        d = np.sqrt(offset+2*S*t-3*t*t)
        y = [t, .5*(S-t-d), .5*(S-t+d)]
        assert np.all(y[1] > t) and np.all(d > 0.) and np.all(g*y[2] < 1)
        # Sorting gives 6 labelings. d(y1,y2)/d(S,Q) = 1/(2*d).
        weights = aw[:, None, None]*bw[None, :, None]*lw[None, None, :]*3*t/d
        answer += [np.sum(weights*law) for law in densities(y, g)]
    return dict(order=order, panels=nbox, cue_ratio=float(answer[0]), jacobi_ratio=float(answer[1]),
                relative_gap=abs(float(answer[0]/answer[1])-1))


def main():
    OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/"edge_triple.json").exists()
    rows = []
    for z in ([1, 4, 9], [1, 4, 10]):
        prev = None
        for k in (20, 40, 60, 80, 120, 160, 240, 320, 480, 640):
            g, w1, w2 = (2.**(-k*num/5) for num in (2, 3, 1))
            results = [integrate(z, k, order) for order in (10, 18, 26)]
            ratio = results[-1]["jacobi_ratio"]
            row = dict(z=z, k=k, delta=2.**(-k), g=g, w1=w1, w2=w2, log_inverse_w2=-log(w2),
                       trials=results, ratio=ratio, logP_strip=log(ratio)+4.5*log(g)+log(w1)+log(w2),
                       relative_order_change=abs(results[-2]["jacobi_ratio"]/ratio-1))
            if prev:
                row["slope"] = (ratio-prev["ratio"])/(row["log_inverse_w2"]-prev["log_inverse_w2"])
            rows.append(row)
            prev = row
        print("z", z, "first, last", rows[-10]["ratio"], row["ratio"], "last slope", row["slope"])
    print("asymptotic local slope", LEAD, "max gap", max(r["trials"][-1]["relative_gap"] for r in rows),
          "max order change", max(r["relative_order_change"] for r in rows))
    data = dict(n=3, N=2, gamma=.4, C=1, log="natural", strip="w2 <= min(x_i/g) <= 1",
                definition="P_strip/(g^(9/2) w1 w2)", predicted_resonant_slope=LEAD, rows=rows)
    (OUT/"edge_triple.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
