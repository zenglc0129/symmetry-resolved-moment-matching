# Exact checks for Sections S8 and S9

Run the following command with assertions enabled.

~~~text
python -B verify.py
~~~

The scripts require Python 3.10 or later, NumPy and SymPy. The checked versions were Python 3.12.10, NumPy 2.4.4 and SymPy 1.14.0. No network, random seed or external data are required. All model parameters, integer ranges and finite-field witnesses are in the code.

The command regenerates both certificates, checks their identities and then compares the results with `results.json`. To print the regenerated JSON without reading that file, use `python -B verify.py --json`. The output stores exact counts as integers and fractions as strings. Some integers exceed the precision of a floating-point JSON reader.

## S8. Eight-site time orbit

The graph consists of periodic, half-filled spin words with site zero in the least significant bit. An exchange is allowed when the middle occupations differ and their outer neighbors agree. The Hamiltonian has unit exchange amplitude and diagonal $\sum_i Z_i Z_{i+2}/4$. The probes are $Z_0,Z_4$.

* The component ranks give the independent minimum 308, the structural minimum 332 and the reflection bound 356 for $70R$.
* Two $13\times13$ rational grids and an independent Laurent coefficient check verify the Gram identity on both 12-dimensional blocks. The generic multiplicities of the Gram eigenvalues give the stronger bound 820.
* For primes 1033, 2857 and 1327, determinant interpolation and spectral projectors with Newton sums agree on all 54 block polynomials. Coefficients are in descending order. Each field gives 12 roots of multiplicity 2, two of multiplicity 4 and one each of multiplicity 16 and 22. This implies a commutator rank of at least 4080 at the witnesses. Section S8 gives the lifting argument and explains why equality holds outside a discrete set of real times.

## S9. Dimension-weighted component memory

The two transfer determinants use $x=e^w$. Their central coefficients give the full and frozen second sums and the frozen count. The two alternating words contribute two to the count and zero to both sums. The code checks the coefficients by run counting and finite sums.

* `exact_coefficients` contains all 47 even lengths from 4 through 96, including the projected memory and its exact frozen correction.
* `full_checks` gives both histograms and the endpoint counts and fractions at the even lengths 4 through 20 and at 32, 64 and 96.
* `fresh_graph` checks every marked component and site mean at the five even lengths through 12. The ranks and memory are also recomputed from the component memberships.

The two geometric sums give $1/36$ and $11/108$, yielding the second coefficient $11/27$. The limiting law and error estimates use the proof in Section S9. The projected memory is a lower bound on the time-averaged autocorrelation in the half-filled sector.
