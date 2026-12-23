# Quadratic-to-Cubic Memory-Query Lower Bounds for First-Order Convex Optimization

**Qian Peng** (corresponding author) and **Peiwei Wu** · 24 December 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py) · [Citation](CITATION.cff)

## Problem

A first-order oracle returns an exact value and a subgradient. The algorithm has unlimited temporary workspace and carries at most $m$ bits between calls. Time is the query ordinal. Any input-dependent position on the read-only random tape counts toward the state. The final state, tape, ordinal and parameters determine the output. Section 1.1 also covers direct use of the last reply with $O(\log D)$ extra bits in the lower-bound argument.

The bounds apply to globally convex, globally 1-Lipschitz functions on $\mathbb R^D$ with a global minimizer of norm below $1/2$. They also apply when queries and output are restricted to the Euclidean unit ball. Randomized bounds use success probability at least $2/3$ on every input and a worst-case query cap.

Write $\ell=\lceil\log_2D\rceil$, $L=\log_2(1/\varepsilon)$, $R=\lfloor L/100\rfloor$, $K=1+m/(D\ell^2)$ and $\varepsilon_D=\exp(-(\ln D)^2)$.

## Main results

| Result | Accuracy and memory | Query lower bound |
| --- | --- | --- |
| Theorem 1, deterministic | $\ell\le R\le D$, all $m$ | $\Omega(DR+D^3R^2/(m+D(R+\ell^2)))$ |
| Theorem 1, extended precision range | $(2+\nu)\log_2D\le L\le100D$, all $m$, fixed $\nu>0$ | $\Omega_\nu(DL+D^3L^2/(m+D(L+\ell^2)))$ |
| Corollary 1, deterministic | $\varepsilon_D$, all $m$ | $\Omega(D\ell^2+D^3\ell^4/(m+D\ell^2))$ |
| Corollary 1, deterministic | $D^{-2-\nu}$, $m=O(D\ell^2)$ | $\Omega_\nu(D^2)$ |
| Corollary 1, deterministic | $e^{-D}$, $m=O(D^2)$ | $\Omega(D^3)$ |
| Theorem 2, unrestricted randomness | $\varepsilon_D$, $K=o(D)$ | $\Omega(D^{3/2}\ell^2/(K\sqrt{K+\ell}))$ |

At $\varepsilon_D$, retaining $O(D\ell^2)$ bits forces $\Omega(D^2\ell^2)$ calls deterministically or with $O(\log D)$ random bits, and $\Omega(D^{3/2}\ell^{3/2})$ calls with unrestricted randomness. The short-tape extension of Theorem 1 holds when $(1+m/(DR))\ell=o(D)$, with $L$ replacing $R$ in the extended range.

For deterministic algorithms, **$\Theta_\nu(D^2L)$ bits are necessary and sufficient for $O(DL)$ calls** in the extended range. Section 4.6 proves the upper bound using [Vaidya’s volumetric cutting-plane method](https://doi.org/10.1007/BF02592216) with rounded constraints. It establishes the memory threshold at the optimal query order. The optimal query count at intermediate memory budgets remains unknown.

At coarser accuracy $D^{-1/2-t}$ for fixed $t>0$ and $m=O(D\ell^2)$, the lower-bound exponents up to logarithmic factors are $1+\min(2t/3,1)$ deterministically and $1+\min(2t/3,1/2)$ with unrestricted randomness. Theorem 2 gives the explicit memory and logarithmic factors.

Theorem 1 and the high-precision part of Theorem 2 extend to strictly convex $C^\infty$ functions with access to the exact restriction on a small ball around each query. Section 9 specifies the radii and the gradient Lipschitz bounds. The radii shrink with the parameters and the gradient Lipschitz constants can be large.

## Proof guide

- Section 1 uses a rounded Gaussian matrix to constrain informative queries to a neighborhood of its graph. A fixed guess of the state and the rows read in a short run leaves the other rows independent.
- Section 2 constructs finite lists of slopes and proves the single-scale deterministic bound. A record of the winning pieces suffices to reconstruct the point replies.
- Sections 3 and 4 use orthogonal steps, dilation and a simultaneous Gaussian estimate on projected fibers. Section 4.4 works through a block with a public winner, an older affine winner and a pending query.
- Sections 5–8 use a fixed distribution of inputs. A common subspace covers every possible continuation from one state before the next label is drawn. Section 7 adapts the residual-space calculation of [Peng and Wu](https://doi.org/10.5281/zenodo.25518502) to the resulting additive correlation error.
- Section 9 controls first appearances of nearly tied objects with independent offsets and transfers exact local agreement to smooth losses. It concludes the proofs of both theorems.
- Appendix A gives the ordered-pair counts and distinguishes the finite examples from the analytic arguments.

## Comparisons

[Blanchard, Zhang and Jaillet, Theorem 3.3 and Appendix C](https://proceedings.neurips.cc/paper_files/paper/2023/file/1395b425d06a50e42fafe91cf04f3a98-Paper-Conference.pdf) already give precision-dependent alternatives for both memory and queries, with logarithmic qualifications. For example, at $e^{-D}$ and $m=O(D^2)$ their stated deterministic minimization bound gives $\widetilde\Omega(D^{7/3-\gamma/3})$ for fixed $0<\gamma<1$. Theorem 1 gives $\Omega(D^3)$ there. The stronger separation-feasibility exponent concerns a different oracle.

For the ball problem at $m=\Theta(D\ell^2)$ and $\varepsilon=1/(4D^{6.5})$, the deterministic bound here is $\Omega(D^2)$ compared with $\Omega(D^{8/5}/\ell)$ in [Menart, Nikolov and Shamir](https://arxiv.org/abs/2607.24827). The randomized gain at this memory is logarithmic at $\varepsilon_D$. Their bounds can be stronger at larger budgets. [Chen and Peng, Theorem 1.1](https://arxiv.org/abs/2306.12534) treat randomized algorithms at the finer tolerance $\exp(-\log^5 D)$. The polynomial-query existence question of [Woodworth and Srebro, Section 4, Question 2](https://proceedings.mlr.press/v99/woodworth19a.html) remains open.

## Build and verification

Run from this directory with Tectonic and Python 3. The verifier uses the Python standard library.

```sh
tectonic -X compile main.tex
python3 -I -B -W error verify.py
```

The expected last line is `PASS. 2367623 ordered support checks. Exact finite instances only.`

The verifier checks all 20 group counts and their sum before printing that line. The separate tie control evaluates the completed loss at $y=0$, $z_0=z_1=1/4$ with all other coordinates zero. Both positive rows give $1/8$. Row 1 passes single-entry interpolation and fails the fixed tie rule, which selects row 0. These singleton controls are outside the ledger.

The two quantile runs have 246,400 nominal center–atom slots each. Using the atoms present at the start of each stage gives 245,280 and 245,760 first threshold checks. Each orthogonal run reconstructs 216 honest winners and one deliberately corrupted intercept. The four-tape example shares a basis, while the proof uses separate spans. The scaled and dyadic examples use fixed data or variant parameters. The Gaussian estimates, uniform list construction, arbitrary-algorithm counts, asymptotic bounds and volumetric upper bound are proved analytically.

## Citation and licensing

Qian Peng, [0009-0009-2486-2485](https://orcid.org/0009-0009-2486-2485) · Peiwei Wu, [0009-0008-3096-1669](https://orcid.org/0009-0008-3096-1669)

Correspondence goes to [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au). See [CITATION.cff](CITATION.cff) for machine-readable citation metadata. The manuscript is licensed under CC BY 4.0 and the code under MIT. See [LICENSE](LICENSE).
