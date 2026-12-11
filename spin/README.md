# Spin reference laws and phase resolution

This module reproduces the exact variances in Figure 1(a) and the 2,400 random draws and 28 time points in Section S11. It uses Python 3.10 or later and NumPy. The reference checks were run with Python 3.12.10 and NumPy 2.4.4 on a CPU, using rational arithmetic for the moment laws and double precision for the spectra.

## Run

From the repository root, use the first command for a read-only check. The second also regenerates all samples in a temporary directory and removes that directory after comparison.

~~~sh
python -B spin/verify.py
python -B spin/verify.py --full
~~~

To retain fresh results, provide a new directory.

~~~sh
python -B spin/verify.py --full ../spin-output
~~~

An existing destination is refused. Keep Python assertions enabled. The retained files are `exact_moments.json`, the plotting table `reference.tsv`, the draw table `d2_draws.tsv`, the spectra `d2_phases.npz` and `phase_layout.json` with component offsets and basis order. The packaged inputs remain unchanged.

## Exact variances

The periodic half-filled ring has probes at sites 0 and $L/2$. Site $i$ is bit $i$ of each integer word. A bond exchanges unlike spins when the two outer spins agree. The verifier rebuilds the connected components and checks the [basis lists](components.json) and [component counts and weights](component_table.tsv). Only $L=6,8,10,12$ enter the comparison.

[Explicit shifted Jacobi polynomials](jacobi_exact.py) give all means and covariances of the first four normalized traces. An independent [three-term recurrence](sampling.py) uses the circular trace identity on self-flip components of the structural law. Both calculations must agree with [the exact moments](../data/raw/exact_moments.json) as rational numbers. The comparison covers 48 means, 192 covariance entries and 12 minimum squared multiplicity sums. Figure 1(a) uses the first diagonal entry of each exact covariance matrix. At six sites the two component prescriptions give $9/1750$ and the structural law gives $1/100$.

## Samples and spectra

| Mode | Rotation |
|---|---|
| `component` | Independent Haar rotation on each connected component |
| `partners` | Shared rotation on distinct flip partners, with a full Haar rotation on each self-flip component |
| `algebra` | Structural Haar law, with independent rotations on the two parity spaces of each mobile self-flip component |
| `fixed_H` | Evolution at the seven specified times under the uniform Hamiltonian |

For each random mode the sample counts are 512, 192, 72 and 24 at the four increasing lengths. Each draw uses phase-corrected complex Gaussian QR. Its PCG64 seed is $4020000000+100000L+10000i+j$, with mode index $i=0,1,2$ in table order and zero-based draw index $j$. Fixed-time rows use $H=\sum_i(K_i+D_i/4)$ at $t=1.37,30,34,38,40,45,50$. These observations have no random seed.

[The draw table](d2_draws.tsv) stores moments, diagnostics and phase counts. In [the NumPy archive](d2_phases.npz), key `L6_algebra`, for example, holds one row per structural draw at length six. Each row concatenates the component spectra in radians. The verifier reconstructs the first four normalized traces, checks all three phase histograms and compares each random draw with its ensemble's exact minimum. For width $w$, assign phases within $w/2$ of 0 or $\pi$ to the corresponding endpoint. On each remaining open semicircle a group ends when the distance from its first point exceeds $w$.

At widths $10^{-9},10^{-7},10^{-5}$ radians the numbers of random draws differing from their predicted minimum are 0, 0 and 21, respectively. These are finite-resolution diagnostics. The 28 time observations are excluded from those counts. Exact spectral multiplicities require a separate argument.

The full replay compares the new and saved scalar fields and the spectra of each component, allowing an absolute tolerance of $2\times10^{-10}$ for floating-point differences. It places the phase cut in the largest empty arc of each saved block before comparing sorted values. This avoids an artificial discrepancy between $-\pi$ and $\pi$. Discrete counts and seeds must match exactly. Small floating-point changes can occur across numerical libraries, especially near a bin boundary.
