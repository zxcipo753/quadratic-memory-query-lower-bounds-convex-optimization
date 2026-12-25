# The Memory Threshold for Query-Optimal First-Order Convex Minimization

**Qian Peng** (corresponding author) and **Peiwei Wu**  
December 24, 2026; expanded December 25, 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py) · [Citation](CITATION.cff)

[Zenodo Archive (v2.0.0)](https://doi.org/10.5281/zenodo.25622043) · [Original v1.0.0 deposit (December 24, 2026)](https://doi.org/10.5281/zenodo.25580599)

## Result

Let $D$ be the dimension, $\varepsilon$ the allowed function-value error, $\ell=\lceil\log_2 D\rceil$, $L=\log_2(1/\varepsilon)$, $Z=1/(\varepsilon\sqrt D)$ and $S=\log_2 Z$. For every sequence $Z\to\infty$, the optimal number of calls is $\Theta(DS)$. **The least persistent memory for $O(DS)$ calls is $\Theta(D^2 S)$ bits.** The lower bound allows arbitrary random tapes. A deterministic algorithm attains both orders.

| Accuracy | Optimal query order | Persistent bits at that order |
| --- | --- | --- |
| $1/(\sqrt D\log D)$ | $\Theta(D\log\log D)$ | $\Theta(D^2\log\log D)$ |
| $D^{-1/2-t}$ for fixed $t>0$ | $\Theta_t(D\ell)$ | $\Theta_t(D^2\ell)$ |
| $\exp(-(\ln D)^2)$ | $\Theta(D\ell^2)$ | $\Theta(D^2\ell^2)$ |
| $\exp(-D)$ | $\Theta(D^2)$ | $\Theta(D^3)$ |

The loss is convex and globally 1-Lipschitz on Euclidean space, with a global minimizer of norm below $1/2$. Each call returns an exact value and one subgradient. The bounds also hold when queries and the output are confined to the closed unit ball. The algorithm has a worst-case query cap and must succeed on every input, with probability at least $2/3$ if randomized. Only the $m$ bits between calls are charged. The query ordinal, fixed parameters and read-only random tape are available. Any input-dependent tape position counts toward memory. Temporary computation is unrestricted. The lower bounds also allow output directly from the last reply.

## Tradeoffs

- Theorem 1 shows that for an absolute small $c_*>0$, $m\le c_*D^2S$ forces $\Omega(DS\min\{(D/\ell)^{1/4},Z^{13/24}\})$ calls.
- Theorem 2 gives $\Omega_\nu(DL+D^3L^2/(m+D(L+\ell^2)))$ deterministic calls for fixed $\nu>0$ and $(2+\nu)\log_2D\le L\le100D$. Its short-tape extension requires $(1+m/(DL))\ell=o(D)$ and covers an initial seed of $O(\log D)$ bits. More generally, it suffices that a set of polynomially many complete tapes have total probability greater than $1/3$.
- At $\varepsilon=\exp(-(\ln D)^2)$ and $m=O(D\ell^2)$, Theorems 2 and 3 give $\Omega(D^2\ell^2)$ calls deterministically and $\Omega(D^{3/2}\ell^{3/2})$ with unrestricted randomness. Theorem 3 gives two bounds with a free precision parameter. The manuscript also treats coarser tolerances and gives explicit local radii and smoothness constants for the smooth extensions.

The intermediate tradeoff and [Woodworth and Srebro's polynomial-query question](https://proceedings.mlr.press/v99/woodworth19a.html) remain unresolved. The claims concern query count and persistent bits. They do not give a running-time bound.

## How to read the proof

Sections 1–5 establish the threshold. The joint rounding of the cuts controls their errors at a single comparison point. The lower bound uses nested boxes for the unrestricted query cost, then replays several continuations of one state with some matrix rows omitted. Section 5 distinguishes the direction an interval can already see from directions yet to be drawn.

Sections 6–8 establish the stronger deterministic tradeoff. Public lists allow the decoder to reproduce a winning affine piece without computing the hidden subspace. Section 9 treats local deterministic replies and transfers the lower bounds to smooth strictly convex functions. The radii can shrink rapidly with dimension.

## Reproduction

From this directory, run Tectonic and Python 3 with the standard library.

```sh
tectonic main.tex
python3 verify.py
```

The expected final line is `PASS. 2367623 ordered support checks. Exact finite instances only.` About 59% of these ordered pairs come from one mixed shifted-object example. The total counts inequalities and gives no measure of independent coverage. The program also checks signs in a rounding rule, product sets of surviving grid values, row omission probabilities, crossing inequalities and deliberate corruptions. These checks are separate from the ordered-pair count. Appendix A explains which constructions use simplified data. Neither the full optimizer nor the quotient-wall optimization is implemented. All asymptotic bounds, algorithmic guarantees, uniform lists and smooth transfers are proved analytically.

## Authors and terms

Qian Peng ([ORCID](https://orcid.org/0009-0009-2486-2485)) · Peiwei Wu ([ORCID](https://orcid.org/0009-0008-3096-1669))

Contact [Qian Peng](mailto:qianpeng@student.unimelb.edu.au). The manuscript and documentation are licensed under CC BY 4.0 and the code under MIT. See [LICENSE](LICENSE).
