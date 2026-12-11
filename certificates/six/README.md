# Six-site control certificate and trace-window checks

From the repository root run

~~~sh
python -B certificates/six/verify.py
~~~

The scripts use Python 3.10 or newer and SymPy. They were tested with Python 3.12 and SymPy 1.14.0. Use normal Python mode with assertions enabled. The two adjacent JSON files are the only data inputs. The check runs offline and writes nothing. A failed identity, rank or reference comparison returns a nonzero exit status.

## What the calculation checks

- **Section S2.** [lie_basis.py](lie_basis.py) enumerates the 20 half-filled six-site words, constructs the controlled parity blocks and finds 32 independent brackets and three diagonal directions. It compares the integer rows and pivot minors with [lie_certificate.json](lie_certificate.json). [physical_basis.py](physical_basis.py) reconstructs the same witnesses from the exchange rule in the full spin basis before projection. Site zero is the least significant bit. A word of length three denotes the right-nested bracket of its three generators.
- **Sections S2–S7.** [exact_constants.py](exact_constants.py) checks 40 exact identities, including the two-trace witness, leading probability factors, crossing Jacobians, logarithmic coefficients and contact thresholds. The three-root area is checked by both rational polygon clipping and integration over a rectangle. Run the script directly for a JSON listing of the identities and residuals.

| Matrix | Rank | Signed minor |
|---|---:|---:|
| Commutators | 32 | 1099511627776 |
| Mobile projection | 33 | 1099511627776 |
| Full Lie algebra | 35 | 4398046511104 |
| Sector traces | 3 | 4 |

All 40 residuals must vanish. [expected.json](expected.json) records the ranks, signed minors and window sizes. The four-root intersection length vanishes at \(s=288\lambda=5\). The three-root area vanishes at \(s=576\lambda=11\). Divide that area by \(9/4\) to obtain the multiplier of the two-test coefficient. At each threshold the regular contribution remains positive.

The Lie certificate concerns independently timed controls on the periodic ring. Attainment of the same error on the uniform Hamiltonian orbit remains open. The analytic arguments for connectedness and the uniform integral remainders are in the supplemental material.
