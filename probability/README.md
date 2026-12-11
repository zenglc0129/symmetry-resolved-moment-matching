# Six-site matching probabilities

[check_six.py](check_six.py) reproduces Table S1 in Section S11, the two leading coefficients in Section S4 and the marginal 95% Wilson intervals for Figure 1(b). The table uses deterministic integration. The figure uses paired Haar samples.

## Run

The script requires Python 3.10 or later, NumPy and SciPy. The included results were obtained with Python 3.12.10, NumPy 2.4.4 and SciPy 1.17.1 using double precision on a CPU. Run this command from the repository root.

~~~sh
python -B probability/check_six.py --out ../six-site-output
~~~

Supply any **new** directory. The output directory may also be given as a positional argument. Relative output names are resolved from the working directory. The script locates its inputs relative to its own file, so it can also run from another directory. It refuses to reuse an existing destination. Keep Python assertions enabled.

The four inputs are [the sample array](../data/raw/obs6/trace_pairs.npy), [its summary](../data/raw/obs6/summary.json), [the plotted frequencies](../data/derived/obs6.tsv) and [the original sampling code](../code/obs6.py). The last file is checked against the checksum in the sample summary. The independent replay does not import it. No network access is needed.

## Compare the results

| Included reference file | Contents |
|---|---|
| [table_s1.tsv](results/table_s1.tsv) | Five rows of normalized probabilities, rounded to six decimal places for validation. The submitted Table S1 displays four decimal places. |
| [integrals.tsv](results/integrals.tsv) | Both probabilities, ratios, quadrature orders and successive changes for each of four refinements |
| [constants.tsv](results/constants.tsv) | Coefficients obtained from the quadrature masses and the closed forms |
| [wilson.tsv](results/wilson.tsv) | Counts, frequencies and confidence limits at nine tolerances for each of three events |
| [checks.json](results/checks.json) | Trace, unitarity, count, interval and quadrature diagnostics |

The separate test applies the same active tolerance $\epsilon$ to each pair of component moments with target $(0,-1)$. The pooled test applies it to their arithmetic mean. Only the latter represents the full physical trace test, with tolerance $\delta=3\epsilon/5$ around $(-2/5,-1/5)$. The physical tolerance column records this conversion for comparison.

Table S1 divides each probability by its leading term, with $K_{\rm sep}=243/(4\pi^4)$ and $K_{\rm pool}=2304\sqrt2/(35\pi^4)$.

| $\epsilon$ | $P_{\rm sep}/(K_{\rm sep}\epsilon^6)$ | $P_{\rm pool}/(K_{\rm pool}\epsilon^{11/2})$ |
|---:|---:|---:|
| 1/4 | 0.619279 | 0.683161 |
| 1/8 | 0.780597 | 0.787091 |
| 1/32 | 0.939429 | 0.934763 |
| 1/128 | 0.984496 | 0.982876 |
| 1/512 | 0.996101 | 0.995667 |

## Paired sample check

The original PCG64 stream uses seed 467131029 and batches of 2,048 pairs of independent $3\times3$ complex Gaussian matrices. Phase-corrected QR produces the Haar draws. The script contracts matrix entries to recover $\operatorname{Re}\operatorname{Tr}(U^j)/3$ for $j=1,2$, compares the archived traces and checks all 27 event masks. Every separate hit also passes the pooled test. The third event counts pairs that pass only the pooled test. At $\epsilon=3/8$, the original 131,072 pairs give 116 separate and 393 pooled hits.

SciPy computes the two-sided 95% Wilson score intervals without continuity correction. These intervals are marginal. The same draws enter every test at every tolerance, so the hit counts are dependent. At the smallest plotted tolerance, $1/4$, the two deterministic probabilities lie inside the corresponding intervals. The ratios in the table show the finite-tolerance correction at that point.

## Finite-window calculation

Take $B=1,2$ active groups, $n=3B$ and $q_i=x_i-1/2$. For each labelled triple $(a,b,c)$, the first two roots form the arcsine Jacobi pair and the last is an independent semicircle singleton. The exact event and joint density are

$$
 \left|\sum_i q_i\right|\le n\epsilon/2,\qquad
 \sum_i q_i^2\le n\epsilon/8,\qquad
 f(q)=\left(\frac{64}{\pi^3}\right)^B
 \prod_{(a,b,c)}\left[(q_a-q_b)^2
 \sqrt{\frac{1-4q_c^2}{(1-4q_a^2)(1-4q_b^2)}}\right] .
$$

Over the five tolerances, $n\epsilon/2<1$, so no coordinate wall cuts the ball. The separate probability is the square of the $B=1$ integral. The pooled probability is the $B=2$ integral.

Let $d=n-1$. In the hyperplane orthogonal to the all-ones vector choose an orthonormal basis $V$ starting with the $B$ pair contrasts. The program uses

$$
 q=\frac{\epsilon u}{2}\mathbf 1+
 \sqrt{\frac{n\epsilon}{8}(1-2\epsilon u^2)}\,Vv,\qquad
 v_i=t_i\prod_{j<i}\sqrt{1-t_j^2},\qquad -1\le u,t_i\le1 .
$$

With $b_i=\mathbf1_{i\le B}$ and $a_i=(d-i)/2+\max(0,B-i)$, the ball measure including the squared contrasts factors into weights $t_i^{2b_i}(1-t_i^2)^{a_i}$. Each has mass $\mathrm{Beta}(b_i+1/2,a_i+1)$. The code sums the quadrature weights and checks these masses. It evaluates the original Jacobi normalizers by a beta moment determinant and a singleton beta integral. This gives an independent product calculation of both leading coefficients. The maximum relative discrepancy in the included results is below $1.8\times10^{-15}$.

For $m=4,6,8,10$ the rule uses $2(m+2)$ Gauss–Legendre nodes for the centroid, $m$ Gauss–Jacobi nodes for each squared contrast coordinate, and $2m$ Gauss–Jacobi nodes for each other signed coordinate. Pair exchange and joint reflection reduce redundant evaluations. Refinement from $(20,8,16)$ to $(24,10,20)$ changed each reported ratio by less than $9\times10^{-14}$ in the reference run. This difference is a convergence diagnostic. Library and platform changes may affect the last digits.

The optional ideal-arithmetic column in [integrals.tsv](results/integrals.tsv) excludes floating-point roundoff. To see its scope, put $\rho=n\epsilon/2$. For the product of square-root corrections, the sum of absolute terms at degree $j$ in $4q_i^2$ is at most $\rho^j$. When $B=2$, include the half power of $1-2\epsilon u^2$ from the radial factor in the expansion. The absolute tail starting at degree $2m$ is at most $T=\rho^{2m}/(1-\rho)$ for $B=1$ and $T=\rho^{2m}/[(1-\rho)(1-2\epsilon/\rho)]$ for $B=2$. After sign averaging, the lower-degree terms are polynomials of degree at most $2m-1$ in each $t_i^2$ and $2m+3$ in $u^2$, including the integer radial power. The rules integrate these terms exactly in ideal arithmetic. The two positive normalized measures give an error estimate $2T$ for each single integral divided by its leading term. The separate case propagates that estimate through squaring. This estimate is conservative at $1/4$, and very small values cannot certify floating-point accuracy.
