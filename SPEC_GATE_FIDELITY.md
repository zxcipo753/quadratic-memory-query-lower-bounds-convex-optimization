# What the Lean 4 theorems establish

**The Memory Threshold for Query-Optimal First-Order Convex Minimization**  
Qian Peng and Peiwei Wu

The formalization proves the finite bounds behind Theorem 1 and both randomized tradeoffs of Theorem 3. The stronger deterministic lower bounds of Theorem 2 remain analytic. Sections 2–4 below identify the exact scope of the thirteen propositions, including the supporting lemmas and executable examples.

**Reference text.** The archive pins `paper/main.tex` from [the published paper](https://doi.org/10.5281/zenodo.25622043) (v2.0.0, 35 pages, [Hexagon 2612.07647](https://hexagonmath.org/2612.07647)). Its SHA-256 is `4a7f42005c94f5d13816a1e2e28a59cfd54caa0a3cac55ae709ac97374d16435`. The [current manuscript](main.pdf) adds a formalization section and retains the theorem and equation numbering. Source line references in this guide refer to the archived text. The descriptions here clarify the shorter comments inside the unchanged archive.

**Where to look.** In the archive, `MemoryQueryLB/SpecDefs.lean` defines the model. `MemoryQueryLB/SpecGate.lean` states the thirteen propositions and their conjunction. In `MemoryQueryLB/MainTheorem.lean`, removing the suffix `Stmt` from each name gives its proof. Appending `_rfl` to the proof name gives the equality with the fully written proposition. The theorem `verified_bundle` proves the conjunction. The project uses Lean 4.35.0 with Mathlib commit `56a005855ea17e0b0958f73ec801ae140b0a1679`.

## 1. Evidence and model

### What was checked

- **Static checks.** `check_lean.py --static-only` checks the manuscript hash, toolchain and Mathlib pins, Lean source restrictions, module graph, theorem signatures and the bytes of the thirteen expanded propositions. `SpecDefs` imports only Mathlib modules. `SpecGate` imports only `SpecDefs`. Neither declares a theorem or lemma. This check stops before invoking Lean.
- **Recorded Lean checks.** The [replay report](4k_replay_report.json) records zero proof modules in the isolated import of `SpecGate`, thirteen definitional equality checks and a matching type for `verified_bundle`. The checker rejects a right-hand side that simply repeats the statement constant. The [log](4k_replay_report.txt) records the computability check and twelve evaluations across ten routines. The four verification stages include the cold build, two Lean export checks and the independent Rust check. Two additional Lean checks used fresh imports.
- **Axioms and counts.** For the thirteen proofs, thirteen equalities and master theorem, the recorded `#print axioms` lists contain exactly `Classical.choice`, `Quot.sound` and `propext`. There are no project axioms or project opaque declarations. Expanding 1,024 inductive records into 1,024 types, 1,124 constructors and 1,026 recursors gives 61,002 declarations from 58,852 records. Of these, 1,755 belong to `MemoryQueryLB`.
- **Time.** The report measures 1,593.68 seconds overall and separately records each replay job's duration. Five jobs shared four workers. Queueing and the subsequent hashing and compression prevent inferring a duration for the build, preliminary checks and export by subtracting the longest job. The archived summary's estimate for that phase is unmeasured.
- **Manual assessment.** The review found no hidden theorem premise in the gate dependencies. This is a judgment about the definitions and proofs. Text comparison, import checks and definitional equality alone cannot establish nontriviality or correspondence with the paper. The JSON field `author_declared_scope` supplies the authors' interpretation. Both `machine_verified_against_manuscript` and `paper_complete` are false.

### Quantifiers and oracle access

Write $\Sigma$ for the state alphabet, called `S : Type` in Lean. The scalar $S$ is `SReal D ε`. The definitions use Euclidean $\mathbb R^D$, $\ell=\lceil\log_2 D\rceil$, $L=\log_2(1/\varepsilon)$, $Z=1/(\varepsilon\sqrt D)$ and $S=\log_2 Z$.

- `ValidBallLoss` requires global convexity and global 1-Lipschitz continuity. `ValidLoss` further requires a global minimizer of norm below $1/2$. `ValidSmoothLoss D u` adds strict convexity, $C^\infty$ regularity and gradient Lipschitz constant at most $13D/u$.
- `FirstOrderAlg` receives a value and a subgradient. `LocalOracleAlg` receives a translated restriction to a closed ball. The query ordinal, parameters and tape are available with the state. The cap $Q$ is worst case. Both models allow a zero-call answer. For the lower bounds, a halting output may even use the entire final reply. The upper-bound witness satisfies the stronger decoding condition in Gate 06.
- In Gates 01–05 the outer quantifiers range over arbitrary probability spaces for the random tape. Success is measurable and has probability at least $2/3$ on each input. First-order success is required for every fixed valid subgradient rule. No finite support assumption is made.
- All five lower bounds give three impossibilities for the same budgets. These concern radius-$u/2$ local access to `ValidSmoothLoss`, first-order access to `ValidSmoothLoss` and first-order access to `ValidLoss`. In Gates 01–04, $\#\Sigma\le 2^m$ and $u=2^{-128\lceil L+\ell+1+m/D\rceil}$ (`uCommon`). Gate 05 has no state restriction and uses `uUnrestricted`, the radius parameter obtained by setting $m=0$.

## 2. The thirteen statements

### Randomized lower bounds

For each of Gates 01–05 there are positive absolute constants and thresholds $D_0,Z_0$. For all $D\ge D_0$, $\varepsilon>0$ and $Z\ge Z_0$, the gate rules out every algorithm with $Q$ **strictly below** a positive constant times the displayed expression. The constants precede all budgets and, where applicable, the choice of $P$. Put $K_P=1+m/(DP)$.

| Gate and proposition | Paper and additional hypotheses | Query scale |
| --- | --- | --- |
| 01 · `theorem1MemoryThresholdStmt` | Theorem 1, (I) · $m\le c_* D^2S$ | $DS\min\{(D/\ell)^{1/4},Z^{13/24}\}$ |
| 02 · `theorem3RandLongStmt` | Theorem 3, (III) · integer $1\le P\le S/64$, $m\le c'_0D^2P$ | $DP\min\{D^{3/8}/(\ell^{1/4}K_P^{1/8}),2^{-8P}Z^{2/3}\}$ |
| 03 · `theorem3RandShortStmt` | Theorem 3, (IV) · integer $1\le P\le S/64$, $K_P\le c_KD$ | $(DP/K_P)\min\{\sqrt D/[\ell(K_P+\ell)]^{1/4},2^{-8P}Z^{2/3}\}$ |
| 04 · `theorem3CoarserP1Stmt` | (VI) · $P=1$, $K_1\le c_KD$ | $(D/K_1)\min\{\sqrt D/[\ell(K_1+\ell)]^{1/4},Z^{2/3}\}$ |
| 05 · `section3UnrestrictedBoxesStmt` | Section 3 · arbitrary state type, even infinite | $DS$ |

`Section5RandTradeoffsEndToEnd.lean` proves the two tradeoffs, obtains Gate 01 with $P=\lfloor S/64\rfloor$ and absorbs the factor $2^{-8}$ into the absolute constant in Gate 04. The finite short-interval hypothesis holds eventually for $K_P=o(D)$. Equation (V), `eq:rand` at $\varepsilon_D=\exp(-(\ln D)^2)$, follows on paper by substitution using $S=\Theta(\ell^2)$. It has no separate Lean export. `Section3BoxesEndToEnd.lean` proves Gate 05 independently.

### The upper bound and the threshold

**06 · `proposition21UpperBoundStmt`.** For absolute $C_Q,C_m>0$, each $D\ge1$, $0<\varepsilon<1/2$ and $Z\ge1$ admits **one** choice of $m,\Sigma,Q$ and deterministic algorithm, fixed before the loss and oracle. `Section2UpperAlgorithm.lean` proves Proposition 2.1 with $C_Q=2^{171}$ and $C_m=2^{94}+1$.

- The bounds are $m\le C_m D^2(1+S)$, $\#\Sigma\le2^m$ and $Q\le C_Q D(1+S)$. Every query is in the open unit ball.
- An early output $y$ satisfies $y=\mathrm{out}(t,s)$ whenever `stepReply t s val g = Sum.inr y`. This holds for every time, state and reply, including unreachable states. A continuing update may use the reply. The constructed decoder is `outputAtEnd s`, independent even of time. Exhaustion uses the final state.
- For every `ValidBallLoss` and every valid adaptive oracle, the result has $\|\widehat x\|\le1$ and $F(\widehat x)-F(x)\le\varepsilon$ simultaneously for every $\|x\|\le1$. There is no interior minimizer hypothesis here.
- For every `ValidLoss` and every fixed valid rule, the same algorithm also satisfies feasibility and `SucceedsFirstOrder` against every global minimizer.

**07 · `exactThetaD2SMemoryThresholdStmt`.** This is the direct conjunction of Gates 06, 05 and 01, in that order. It includes both loss clauses and the decoding condition. Section 5 below gives the asymptotic deduction.

### Rounding, Gaussian estimates and smooth losses

**08 · `lemma22StreamingRoundingStmt`.** For $1\le D\le T$ and $\eta>0$, Lemma 2.2 uses at most $(T+1)2^{6D^2}$ states. A single initial state and transition precede any adaptive stream. With $e_t$ the error in the grid output, the bounds are $\|e_t\|_\infty\le\eta$, $\langle e_t,y_t\rangle\le0$ and $\sqrt{\sum_{t<q}\langle e_t,u\rangle^2}\le32\eta\sqrt T\|u\|$ for every $q\le T$ and $u$.

**09 · `lemma11GaussianMeasureAndRowStmt`.** The rows before rounding are independent continuous standard Gaussian vectors scaled by $1/(20\sqrt D)$. For $D>0$, $\Delta>0$ and $\sqrt{rn}\,\Delta/2\le1/10$, the probability that the rounded operator norm exceeds $1/2$ is at most $2\cdot9^{r+n}e^{-8D}$. For Lemma 1.1, assume positive $M_0,\Delta,\sigma,\eta$, $\sqrt n\,\Delta M_0\le\sigma$ and $120\sqrt D\,\sigma/\eta\le1$. At most $2^B$ descriptions nominate at most $q$ rows each. The decoder depends only on those integer rows. The event that some description passes the $k$ norm, distance and residual tests is measurable and has probability at most $2^B(120\sqrt D\,\sigma/\eta)^{k(r-q)}$, with natural-number subtraction in Lean. The proof needs no decoder measurability hypothesis.

**10 · `section9ExplicitSmoothTransferStmt`.** Take $D\ge1$, $0<u\le1/10$ and a nonnegative globally convex 1-Lipschitz loss $F_U$ with a zero $x_*$ of norm at most $\sqrt5/6$. Section 9.2's smoothed loss belongs to `ValidSmoothLoss D u`. Its gap at $\widehat x$ is at least $(F_U(\widehat x)-101u)/(1+100u)$. Agreement on a radius-$u$ ball implies agreement of the smoothed losses on the concentric radius-$u/2$ ball.

The simulations in `Section9SmoothExplicit.lean` run in one direction each. A radius-$u$ view of the original loss supplies the radius-$u/2$ view of its smoothing. A positive-radius local view of a differentiable convex loss supplies its value and unique subgradient at the center. Both simulations preserve outputs, state alphabet and call cap. Neither provides a converse. Gate 10 takes impossibility for smooth local access as an explicit hypothesis of its first-order implication. Gates 01–05 establish the required local impossibilities internally.

### Supporting results

**11 · `section1XorCountingAndThresholdStmt`.** Applying the XOR pad twice with the same key recovers the message. For a finite set $\Omega$, a function $J$ to $m$-bit strings and any ciphertext $b$, exactly $\#\Omega$ pairs $(\omega,K)$ satisfy $J(\omega)\oplus K=b$. Imposing $J(\omega)=j_0$ leaves $\#J^{-1}(j_0)$ pairs. These counts yield independence under the nonempty uniform finite product law. Separately $d^4\,2^{-d}\le1$ for integer $d\ge64$. The counts impose no relation between $d$ and the finite experiment.

**12 · `section678SelectedHelperLemmasStmt`.** The twelve clauses from `Section678DeterministicTradeoff.lean` are detailed in §3.1. They give finite, geometric and algebraic steps under their stated hypotheses.

**13 · `computableRoutinePropertiesAndWitnessesStmt`.** In addition to the ten properties in §3.2, `Section9ComputableAndWitnesses.lean` gives two existence proofs for $D\ge1$. For $0<u\le1/10$ it smooths $\tfrac12\max(0,\|x\|-\tfrac12)$ to witness `ValidSmoothLoss`. For $0<\varepsilon<1/2$, $Z\ge1$ it uses the upper-bound solver with a one-point Dirac tape to witness `RandFirstOrderSolves` for `ValidLoss`. No lower-bound budget is imposed. There is no separate `RandLocalSolves` existence clause.

## 3. Individual clauses of Gates 12 and 13

### 3.1 Gate 12 — twelve supporting lemmas

The numbering follows `SpecGate.lean`, lines 334–396. In particular, the hypotheses in clauses 3, 4 and 7 and the factors in clause 12 are those of the propositions themselves.

1. **`reverse_markov_shift`.** For finite nonnegative weights of total mass one and $0\le f\le1$, a weighted mean of at least $p/2$ gives mass at least $p/4$ to $\{f\ge p/4\}$. Computing the mean under the continuous law is a separate step.
2. **`gaussian_mean_change_shift`.** Completing the square gives $2\|x+w\|^2-\|x+v\|^2=\|x+2w-v\|^2-2\|v-w\|^2$.
3. **`gaussian_mean_change_cauchy_schwarz`.** For a finite index set, assume $0\le a_i\le1$ and $C=\sum_i\exp(-\beta\|x_i+2w-v\|^2)>0$. With $f(z)=C^{-1}\sum_i a_i\exp(-\beta\|x_i+z\|^2)$, one has $f(w)^2\exp(-2\beta\|v-w\|^2)\le f(v)$. The common normalization need not make these values probabilities. The paper treats the continuous Gaussian comparison and hit estimate analytically.
4. **`quantile_cap_support_and_offender`.** Suppose $d,h\ge0$, $\|g\|,\|g_*\|\le4$, $\|Y-du\|\le2h$ and $1/(10\sqrt n)\le q_u\le\langle g_*,u\rangle$. Then $\langle g_*,Y\rangle\ge d/(10\sqrt n)-8h$. If $\langle g,Y\rangle>\langle g_*,Y\rangle+20h$, then $d>0$ and $\langle g,u\rangle>q_u$. The hit is an input. The paper supplies the construction of the cap and the estimate of its mass.
5. **`single_scale_own_and_within`.** Let $a>0$, $g=r'-v_j$ and $S_{\rm end}=S_{\rm prev}+v_j+S_{\rm tail}$. Assume $\langle g,S_{\rm prev}\rangle,\langle r',v_j\rangle,\langle g,S_{\rm tail}\rangle\le1/8$ and $\|v_j\|^2\ge3/4$. Then $\langle g,S_{\rm end}\rangle\le-3/8$ and $a+\langle g,4aS_{\rm end}\rangle\le-a/2$. This does not construct simultaneous winners.
6. **`single_scale_within_separation`.** For $N\ge1$, $0\le i<j\le N$, $V>0$, $s\ge0$, $\alpha=10^{-4}/N$ and $s/32\le V$, put $d_t=1-t/(2N)$. The hypotheses $d_i(a+H_i)/8\le V$ and $g\cdot y\le H_i+20\alpha s$ give $d_j(a+g\cdot y)/8\le(1-1/(2N)+80\alpha)V<V$. Eligibility and protection of the replies remain separate.
7. **`frozen_projection_and_card_bound`.** Let $h\ge1$, $\|v\|\le2$, $\|u_i\|=1$ and $S_i=\sum_{j<i}u_j$. Assume $\langle v,u_i\rangle=0$ whenever $|\langle v,S_i\rangle|\ge2^h$. Then $|\langle v,S_i\rangle|\le2^h+2\le2^{h+1}$ for every $i$. The lemma does not select the steps.
8. **`frozen_directions_card_le`.** For a finite set and nonnegative integer ages, $\sum_x4^{-\mathrm{age}(x)}p_x^2\le2N$ bounds the number of $x$ with $|p_x|\ge2^{\mathrm{age}(x)}$ by $2N$. The weighted bound is assumed.
9. **`energy_exp_numerical_ineq`.** For integers $n,b\ge1$ and $0\le N\le10^{-9}n$, let $\lambda=400b$ and $\beta=16\lambda^2/(nb)$. Then $2^{4b+1}\exp(N\beta)<\exp(\lambda/8)$. The energy induction, terminal potential and joint selection probability in Lemma 7.2 are outside this scalar estimate.
10. **`multiscale_terminal_rounded_and_dilation`.** Under $t_e\ne0$, $\omega,a>0$, the finite geometric tail is below $a/4$ and the difference between the nominal and rounded scores lies in $[0,\omega)$. For $h\ge1$, $D\ge2$ and $L_i>0$ the third clause gives $(100\cdot2^{-12})^h(1+2/D^3)L_i<L_i/4$. Center coding and protection at all scales remain separate.
11. **`fiber_contraction_and_prekopa_step`.** For convex $T$, $\bar x,x\in T$ and $0\le d_0\le1$, $\bar x+d_0(x-\bar x)\in T$. For $0<\theta<1$ and positive $A_f,A_g,f_s,g_t$ with $f_s^{1-\theta}g_t^\theta\le h$, the pointwise bound is $A_f^{1-\theta}A_g^\theta\le h((1-\theta)A_f/f_s+\theta A_g/g_t)$. It supplies no integral log-concavity or fiber-mass estimate.
12. **`deterministic_block_count_all_memory`.** Take real $D\ge4$, $1\le\ell\le R$, $m\ge0$, $0<c\le1/4$ and $c_0>0$. Set $k=1000(1+m/(DR))$, $\Gamma=kR+\ell^2$ and $A=DR+D^3R^2/(m+D(R+\ell^2))$. The two implications are

    - If $k>cD/8$, then $(c/16000)A\le DR$.
    - If $k\le cD/8$, then $\min(1,cc_0/16000)A\le DR+(cc_0/8)D^2R^2/\Gamma$.

    These are the factors in the Lean statement, correcting the informal second-case comment in `Section678DeterministicTradeoff.lean`. The proof uses a real $k$. It does not round the schedule or count the calls $E B_0 T$ in §8.3, where $E$ is the number of frames.

### 3.2 Gate 13 — ten computable routines

`SpecDefs.lean` defines the following ten routines and the auxiliary sign enumerator `enumSignVectors`. Each row describes the exported property. The replay log also records twelve fixed examples.

| Routine | Proved property and scope |
| --- | --- |
| `centeredModSub` | For $M>0$ and $-M<2(b_1-b_2)<M$, the routine recovers $b_1-b_2$ from the residues of $b_1+C$ and $b_2+C$ modulo $M$ for any integer $C$. |
| `mnsParityXorPad` | Applying the same key twice recovers the message. Gate 11 also counts finite fibers. |
| `bssBarrierScore` | The score is unchanged by $z\mapsto-z$ for arbitrary rational matrix inputs. |
| `selectBssSignStep` | Returning `some z` implies score at most $3\Delta_0/4$ and $z\cdot y\le0$. There is no general existence or support conclusion, or identification with the real rounder. |
| `wallQuotientQ` | The formula $(w\cdot Y-h)/(1+w\cdot w)$ holds by definitional equality (`rfl`). Optimality is outside this clause. |
| `crossingLowerBoundQ` | The value is at least $(1-3\tau/2)d_i h_i$ when $0<\tau\le1/100$, $d_i,h_i>0$ and $w\ge0$. |
| `graphTemplateValQ` | The result is nonnegative. The norm and hidden value are supplied as rational inputs. |
| `roundedInterceptIntQ` | For $\omega>0$, the integer $I$ satisfies $I\le q<I+1$ for $q=(t_e^2d_i a-t_ed_i(g\cdot b_e))/(8\omega)$. |
| `boxFrameScoreQ` | The score at $(v,v)$ is nonpositive if every coordinate of $v$ has absolute value at most one. |
| `paramScheduleCheckQ` | A closed Boolean returns true. Its three arithmetic groups contain four scalar inequalities, one in `crossOk`, two in `cellOk` and one in `hypOk`. A fixed two-dimensional sign search also succeeds. |

## 4. What remains analytic

- **Theorem 2, Corollary 1 and (VII).** The multi-frame oracle execution in Sections 6–8, the remaining continuous and combinatorial analysis, and the deterministic limited-tape, polynomial-accuracy and smooth local extensions lie outside the formalization. The twelve lemmas do not establish the public lists, simultaneous estimates, stopping probabilities or the integer product $E B_0 T$.
- **Section 1.3.** Gate 11 does not construct the spherical rows, legal offset query, near-null net index, information budgets, independent key extraction or prior estimate. It does not prove the almost-sure failure of $G(d^4 2^{-d},1)\subseteq G(2^{-d},0)$. The continuous Gaussian law in Gate 09 belongs to a different experiment.
- **Executable code.** General correctness, equivalence to the real-valued constructions and the separate Appendix A script `verify.py` are outside Gate 13. The Python examples do not appear in the Lean archive.

## 5. Asymptotic deductions from finite inequalities

The export contains no separate limit theorem or infimum over algorithms. As $D,Z\to\infty$, both entries of $\min\{(D/\ell)^{1/4},Z^{13/24}\}$ diverge. Thus for any fixed call factor, Gate 01 eventually excludes that multiple of $DS$ at $m\le c_*D^2S$. Gate 05 gives the unrestricted lower bound. Since $1+S\le2S$ eventually, Gate 06 gives matching orders for queries and memory. This yields Theorem 1's $\Theta(D^2S)$ threshold at the optimal query order $\Theta(DS)$.

In Gate 09, setting $r+n=D$ gives $2\exp((\ln 9-8)D)\to0$ under the rounding condition. This is the deduction of `eq:goodnorm` in the paper.

## 6. Differences between witnesses in the paper and Lean

The following choices preserve the rates. They matter for readers comparing the proofs or reproducing concrete examples.

1. **Dimension split.** In odd dimensions the paper (line 420) sets $n=\lfloor D/2\rfloor$, whereas `Section5RandTradeoffsEndToEnd.lean` sets $r=\lfloor D/2\rfloor$. Both use $r+n=D$.
2. **Failure of the norm test.** The paper (lines 469–470 and 2445–2448) substitutes zero. `Section5WallGeometry.lean` substitutes $\tfrac12\max(0,\|x\|-\tfrac12)$ and the proof charges the full probability of norm failure. The two smoothed functions can differ.
3. **Smoothing.** The paper (lines 2409–2414) illustrates an exponential bump and translates along the first $z$ coordinate. `SpecDefs.lean` uses a normalized Mathlib `ContDiffBump` and the first ambient coordinate, a $y$ coordinate when $n>0$. In each construction the two radii and the shift length sum to $u/2$. Appendix A examples specific to the $z$ shift require their own checks.
4. **Modulus.** The paper (lines 830–834) takes a power of two exceeding $8/h+4$. `Section2UpperAlgorithm.lean` uses $\lceil8/h\rceil+5$ and counts the cardinality directly.
5. **Sign choice.** The paper (line 639) takes the first acceptable signs. `Section2Rounding.lean` uses a fixed classical choice, allowed by the model's unrestricted temporary computation. The executable rational search in Gate 13 is separate.

## 7. Lean modules

Paths below are relative to the root of the source archive.

| Layer | Module | Lines | Role |
| :--- | :--- | ---: | :--- |
| Root | `MemoryQueryLB.lean` | 39 | Root library module importing all 23 submodules |
| Pure Spec | `MemoryQueryLB/SpecDefs.lean` | 507 | Mathlib-only definitions, models, continuous Gaussian measure, §9.2 `smoothLoss`, 10 computable routines + 1 helper |
| Pure Spec | `MemoryQueryLB/SpecGate.lean` | 451 | 13 closed `Prop` statements + `VerifiedBundleStmt` (`solution_modules_loaded = 0`) |
| Shared | `MemoryQueryLB/OracleSlots.lean` | 430 | Deterministic/local oracle execution traces & replay equivalence |
| Section 1 | `MemoryQueryLB/Section1GaussianMeasure.lean` | 1,128 | Finite Gaussian tail estimate underlying `eq:goodnorm` & Lemma 1.1 (`row`) |
| Section 1 | `MemoryQueryLB/Section1GraphAndRow.lean` | 1,094 | Graph template geometry, `ValidLoss` properties, supporting §1.3 XOR/counting/threshold facts |
| Section 2 | `MemoryQueryLB/Section2CuttingPlane.lean` | 876 | Volumetric potential, matrix update, log-progress & BSS barrier inequalities |
| Section 2 | `MemoryQueryLB/Section2Rounding.lean` | 1,059 | Lemma 2.2 finite-state streaming BSS normal rounder ($\le (T+1)\cdot 2^{6D^2}$) |
| Section 2 | `MemoryQueryLB/Section2VolumetricEngine.lean` | 925 | Volumetric center existence, stationarity, self-concordant leverage bounds |
| Section 2 | `MemoryQueryLB/Section2VolumetricSteps.lean` | 1,450 | Single-step volumetric barrier potential gain & feasible polytope invariants |
| Section 2 | `MemoryQueryLB/Section2DeletionInsertion.lean` | 1,384 | Constraint deletion/insertion amortization & bit-width maintenance |
| Section 2 | `MemoryQueryLB/Section2UpperAlgorithm.lean` | 2,514 | Proposition 2.1 explicit `FirstOrderAlg` (feasible, state-only halting) + Gate 07 finite conjunction |
| Section 3 | `MemoryQueryLB/Section3NestedBoxes.lean` | 420 | Nested-box frame geometry & entropy charge inequalities |
| Section 3 | `MemoryQueryLB/Section3BoxesEndToEnd.lean` | 3,639 | Section 3 unrestricted-memory $\Omega(DS)$ lower bound (end-to-end) |
| Section 4 | `MemoryQueryLB/Section4ReplayAndSampling.lean` | 406 | Rademacher labels & memory-bounded replay compression lemmas |
| Section 4 | `MemoryQueryLB/Section4AdaptiveReplay.lean` | 3,581 | Adaptive local-oracle transcript compression & block nomination engine |
| Section 5 | `MemoryQueryLB/Section5WallAndCrossing.lean` | 793 | Quotient wall, concave quadratic dual, and crossing lower bound (`eq:cross`) |
| Section 5 | `MemoryQueryLB/Section5WallGeometry.lean` | 2,337 | High-dimensional wall geometry, slab projection & frame entry control |
| Section 5 | `MemoryQueryLB/Section5RandEngine.lean` | 1,400 | Coordinate involution averaging & multi-frame randomized bad-event engine |
| Section 5 | `MemoryQueryLB/Section5RandTradeoffsEndToEnd.lean` | 2,851 | Theorem 1 (`eq:threshold`), Theorem 3 (`eq:long`, `eq:short`, `eq:coarser`) end-to-end |
| Sections 6–8 | `MemoryQueryLB/Section678DeterministicTradeoff.lean` | 622 | Twelve selected finite, geometric, and algebraic helper lemmas supporting §§6–8 (Gate 12) |
| Section 9 | `MemoryQueryLB/Section9SmoothExplicit.lean` | 1,477 | Explicit §9.2 $C^\infty$ smoothing (`ValidSmoothLoss`, `13D/u`, locality, transfer) |
| Section 9 | `MemoryQueryLB/Section9ComputableAndWitnesses.lean` | 193 | Ten specific computable-routine properties + non-vacuity witnesses (Gate 13) |
| Entrypoint | `MemoryQueryLB/MainTheorem.lean` | 417 | 13 closed gate proofs + 13 raw-UTF8 `*_rfl` readbacks + `verified_bundle` (27 targets) |
| **Total** | **24 modules** | **29,993** | Counts include comments and blank lines. |
