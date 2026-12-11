# Symmetry-resolved moment matching on unitary orbits

This repository contains the data, Python code and computational certificates for the article and its supplemental material, including Figures 1, 2 and S1 and Table S1. The main example is the half-filled six-site XNOR ring. A structural Haar draw tests statistical matching. A separate determinant constraint limits what the controlled dynamics can attain.

## Reproduce the results

Download or clone this repository and open its root directory. The reference calculations used CPython 3.12.10 on a CPU. In a fresh virtual environment, run the following commands.

~~~sh
python -m pip install -r requirements.txt
python -B reproduce.py
python -B reproduce.py --full --out ../moment-results
~~~

The first check verifies the SHA-256 manifest, rebuilds the algebraic and combinatorial certificates, checks the stored spectra, exports all plotted series and redraws all three figures. The full run also regenerates the random samples, the 28 time observations, the singular integrals and Table S1. After installing the dependencies, both commands work offline. Leave Python assertions enabled.

Omit `--out` to use temporary storage. To retain output, give a new directory. The full run writes `report.json`, `numerical_replay.json`, fresh spin and probability records, three tab-separated series and PNG/PDF figures. A mismatch in a required check stops the run with a nonzero exit status. PNG byte comparisons are diagnostic because font rasterization and compression can change across systems. The plotting tables must agree exactly.

## Where each result comes from

| Location in the paper | Inputs and checks |
| --- | --- |
| Figure 1(a), S11 | [Spin components, exact moments and phase counts](spin/README.md) for lengths 6, 8, 10 and 12. The plotted variance is the first diagonal covariance entry in [the exact moment records](data/raw/exact_moments.json). |
| Figure 1(b), S4 and S11 | [Sampling code](code/obs6.py) and [131,072 paired draws](data/raw/obs6/trace_pairs.npy). PCG64 seed 467131029. The float64 array has axes draw, active component and trace order, with shape (131072, 2, 2). The same samples serve all tests. |
| Table S1 | [Independent recount and finite-window integration](probability/README.md). Compare the five pairs of normalized probabilities in [the table](probability/results/table_s1.tsv) at six decimal places in the archive. The submitted Table S1 displays these same values rounded to four decimal places. |
| Figure 2, S6 and S7 | [Four-root quadrature](code/four_global.py), [three-root quadrature](code/edge3_global.py) and [local strips](code/edge_strip.py). The [plotted series](data/derived/singular.tsv) identify the source JSON for every point. |
| Figure S1 | [Interior refinement](code/four_refine.py) and [wall refinement](code/edge3_refine.py). The legend uses the scaled parameter σ. The last contacts occur at σ = 5 and σ = 11, respectively, and the final right-panel setting 72/5 equals 14.4. |
| S2–S7 | [Six-site Lie ranks, trace bounds and exact integral constants](certificates/six/README.md). |
| S8 and S9 | [Eight-site spectral multiplicities and projected memory](certificates/physical/README.md). |

[The numerical replay](code/replay_core.py) compares the seven recalculated data sets with the archived records. It omits timing and environment metadata. For floating-point scalars it requires an absolute difference below 10⁻⁸ times the larger of one and the two magnitudes. Individual entries of the paired trace array must agree within 10⁻¹². The spin and probability checks describe their own tolerances in their module guides. [The series exporter](code/export_series.py) checks the connection between the saved records and the inputs of [the plotting script](code/paper_figures.py) when run through the driver.

## Interpretation

Only the pooled test corresponds to the two full physical traces, with physical tolerance equal to three fifths of the active tolerance. The sampled frequencies describe finite windows. Successive quadrature changes measure numerical stability without providing rigorous error bounds. The sharp maximum error of 3/10 applies to independently timed pulses. Whether a fixed uniform Hamiltonian attains it remains open. The projected memory gives a lower bound on the time-averaged autocorrelation. Proofs and limiting assumptions are in the article and its supplemental material.
