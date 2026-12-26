# The Memory Threshold for Query-Optimal First-Order Convex Minimization

**Qian Peng** (corresponding author) and **Peiwei Wu**  
December 24, 2026

[Manuscript](main.pdf) · [LaTeX](main.tex) · [Lean 4 sources](MemoryQueryLB_v300_P0Fixed_4Stage2Kernel_verified.tar.gz) · [Formalization guide](SPEC_GATE_FIDELITY.md) · [Citation](CITATION.cff)

The Lean development uses the [published manuscript on Zenodo](https://doi.org/10.5281/zenodo.25622043) (v2.0.0, [Hexagon 2612.07647](https://hexagonmath.org/2612.07647)) as its reference. The manuscript here adds a section on the formalization. Its mathematical statements are unchanged.

## Result

Let $D$ be the dimension, $\varepsilon$ the allowed function-value error, $\ell=\lceil\log_2 D\rceil$, $L=\log_2(1/\varepsilon)$, $Z=1/(\varepsilon\sqrt D)$ and $S=\log_2 Z$. As $D, Z\to\infty$, the optimal number of calls is $\Theta(DS)$. **The least persistent memory for $O(DS)$ calls is $\Theta(D^2 S)$ bits.** The lower bound allows arbitrary random tapes. A deterministic algorithm attains both orders.

| Accuracy | Optimal query order | Persistent bits at that order |
| --- | --- | --- |
| $1/(\sqrt D\log D)$ | $\Theta(D\log\log D)$ | $\Theta(D^2\log\log D)$ |
| $D^{-1/2-t}$ for fixed $t>0$ | $\Theta_t(D\ell)$ | $\Theta_t(D^2\ell)$ |
| $\exp(-(\ln D)^2)$ | $\Theta(D\ell^2)$ | $\Theta(D^2\ell^2)$ |
| $\exp(-D)$ | $\Theta(D^2)$ | $\Theta(D^3)$ |

The loss is convex and globally 1-Lipschitz on Euclidean space, with a global minimizer of norm below $1/2$. Each call returns an exact value and one subgradient. The bounds also hold when queries and the output are confined to the closed unit ball. The algorithm has a worst-case query cap and must succeed on every input, with probability at least $2/3$ if randomized. Only the $m$ bits between calls are charged. The query ordinal, fixed parameters and read-only random tape are available. Any input-dependent tape position counts toward memory. Temporary computation is unrestricted. The lower bounds also allow output directly from the last reply.

## Tradeoffs

- Theorem 1 shows that for a sufficiently small absolute $c_*>0$, $m\le c_*D^2S$ forces $\Omega(DS\min\{(D/\ell)^{1/4},Z^{13/24}\})$ calls.
- Theorem 2 gives $\Omega_\nu(DL+D^3L^2/(m+D(L+\ell^2)))$ deterministic calls for fixed $\nu>0$ and $(2+\nu)\log_2D\le L\le100D$. Its short-tape extension requires $(1+m/(DL))\ell=o(D)$ and covers an initial seed of $O(\log D)$ bits. More generally, it suffices that a set of polynomially many complete tapes have total probability greater than $1/3$.
- At $\varepsilon=\exp(-(\ln D)^2)$ and $m=O(D\ell^2)$, Theorems 2 and 3 give $\Omega(D^2\ell^2)$ calls deterministically and $\Omega(D^{3/2}\ell^{3/2})$ with unrestricted randomness. Theorem 3 gives two bounds with a free precision parameter. The manuscript also treats coarser tolerances and gives explicit local radii and smoothness constants for the smooth extensions.

The intermediate tradeoff and [Woodworth and Srebro's polynomial-query question](https://proceedings.mlr.press/v99/woodworth19a.html) remain unresolved. The claims concern query count and persistent bits. They do not give a running-time bound.

## How to read the proof

Sections 1–5 establish the threshold. The joint rounding of the cuts controls their errors at a single comparison point. The lower bound uses nested boxes for the unrestricted query cost, then replays several continuations of one state with some matrix rows omitted. Section 5 distinguishes the direction an interval can already see from directions yet to be drawn.

Sections 6–8 establish the stronger deterministic tradeoff. Public lists allow the decoder to reproduce a winning affine piece without computing the hidden subspace. Section 9 treats local deterministic replies and transfers the lower bounds to smooth strictly convex functions. The radii can shrink rapidly with dimension.

## What Lean proves

The [formalization guide](SPEC_GATE_FIDELITY.md) matches each of the thirteen propositions in `MemoryQueryLB/SpecGate.lean` to the paper. Their conjunction is proved in `MemoryQueryLB.MainTheorem.verified_bundle`.

- **Theorem 1.** Gate 07 combines the query penalty below the memory threshold (01), the unrestricted-state lower bound (05) and Proposition 2.1 (06). The same deterministic finite-state algorithm meets both resource bounds, queries the open unit ball and returns an $\varepsilon$-optimal point in the closed unit ball against adaptive subgradient choices. Even at an early stop the output is determined by the query ordinal and the finite state. The asymptotic threshold follows from these finite inequalities as $D,Z\to\infty$.
- **Theorem 3.** Gates 02–04 prove both tradeoffs and the $P=1$ corollary. With $K_P=1+m/(DP)$, the short-interval hypothesis $K_P\le c_KD$ holds eventually when $K_P=o(D)$. The specialization at $\varepsilon=\exp(-(\ln D)^2)$ in equation (V) is a deduction in the paper. Gates 08–10 cover streaming rounding, the Gaussian tail and row estimates, and smoothing. A local view provides the first-order reply for a smooth loss. The proof uses this direction of simulation.
- **Partial results.** Gate 11 gives XOR recovery, two finite counts and a numerical inequality. The continuous posterior counterexample remains analytic. Gate 12 supplies twelve lemmas for Sections 6–8. Theorem 2, Corollary 1, the deterministic bound (VII) and the limited-tape, polynomial-accuracy and smooth local extensions remain analytic. Gate 13 gives one property of each of ten computable routines and witnesses for a smooth loss and a first-order solver. General executable correctness and equivalence with the real constructions are outside its scope.

### Reading the evidence

The [JSON report](4k_replay_report.json) and [text log](4k_replay_report.txt) record a cold build, two Lean export checks, a Rust `nanoda_bin` check and two fresh Lean checks. The four stages use two independent kernels. All five replay commands exited successfully. The export has **61,002 expanded declarations**, including dependencies, of which **1,755** are in the project namespace. All 27 targets depend only on `Classical.choice`, `Quot.sound` and `propext`. There are no project axioms.

The checker compares the thirteen Lean statements with their expansions and checks the imported modules. The mathematical interpretation of those statements, including the assessment of their hypotheses, comes from manual review. The report marks both `machine_verified_against_manuscript` and `paper_complete` as false. It records the total elapsed time and individual job durations. Five jobs shared four workers, so those durations cannot determine the time spent before replay.

The source archive and both reports are unchanged. The archive contains the manuscript that the checker hashes as `paper/main.tex`. Leave it in place. The updated [guide](SPEC_GATE_FIDELITY.md) here clarifies the archived comments, hypotheses and timing. The report's `archive_sha256` identifies the compressed proof export, which is absent from this distribution. Use [SHA256SUMS.txt](SHA256SUMS.txt) for the source archive and the other files here.

## Reproduction

To check the files and run the static checks with Python 3, extract into a separate directory. Extraction in place would overwrite the updated formalization guide and the replay reports.

```sh
shasum -a 256 -c SHA256SUMS.txt
proof_dir=$(mktemp -d)
tar -xzf MemoryQueryLB_v300_P0Fixed_4Stage2Kernel_verified.tar.gz -C "$proof_dir"
python3 -I -B "$proof_dir/check_lean.py" --static-only
```

The static check needs no Lean installation. The recorded full replay used Python 3.13 and Lean 4.35.0 on Linux x86-64. To reproduce it, use a fresh extraction without a project build directory (`.lake/build`). Supply the dependencies in `lake-manifest.json` and make the six binaries pinned in `expected_linux_bins.json` available to `lake env`. The archive omits these binaries and the dependency cache. Write the new evidence to separate files.

```sh
(
  cd "$proof_dir" || exit 1
  LEAN_NUM_THREADS=4 python3 -I -B check_lean.py --cold --fresh --threads 4 \
    --json-out rerun.json --report-out rerun.txt --archive rerun.ndjson.gz
)
```

### Manuscript and finite examples

The included PDF was compiled with Tectonic 0.17.0 using locally cached resources. To reproduce that build with the same cache, run `tectonic -C --untrusted main.tex` in a copy of the manuscript directory.

Appendix A describes [the separate Python examples](https://github.com/zxcipo753/quadratic-memory-query-lower-bounds-convex-optimization/blob/8d370bb583761ef7f4ae33d85d01ac328b74d107/verify.py). Running that script with Python 3 checks 2,367,623 ordered support inequalities on finite instances. One example accounts for about 59% of the count. These examples are independent of Lean and supply no asymptotic guarantee.

## Authors and terms

Qian Peng ([ORCID](https://orcid.org/0009-0009-2486-2485)) · Peiwei Wu ([ORCID](https://orcid.org/0009-0008-3096-1669))

Contact [Qian Peng](mailto:qianpeng@student.unimelb.edu.au). The manuscript and documentation are licensed under CC BY 4.0 and the code under MIT. See [LICENSE](LICENSE).
