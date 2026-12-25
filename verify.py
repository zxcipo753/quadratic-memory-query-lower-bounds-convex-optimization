#!/usr/bin/env python3
"""Exact finite transcript audits and adversarial regression cases.

The examples include variants of the constructions, with the differences
documented at the tests. They do not generate simultaneous Gaussian lists
or certify the asymptotic theorems. The ledger counts the designated
transcript audits only, excluding isolated positive and negative controls.
"""

from fractions import Fraction as F
from itertools import product
from random import Random


def check(flag, why):
    if not flag:
        raise AssertionError(why)


def dot(a, b):
    check(len(a) == len(b), "dimension mismatch")
    return sum(x * y for x, y in zip(a, b))


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def mul(c, x):
    return tuple(c * a for a in x)


def sub(x, y):
    return add(x, mul(-1, y))


def affine_reply(planes, x):
    scores = [dot(g, x) + b for g, b in planes]
    value = max(scores)
    return x, value, planes[scores.index(value)][0]


def audit(data, minimizer=None, evaluator=None):
    """All ordered inequalities, exact value if supplied, global-minimum witness."""
    rows = list(data)
    if minimizer is not None:
        z, b = minimizer
        check(dot(z, z) <= 1, "witness outside unit ball")
        rows.append((z, b, (0,) * len(z)))
    for i, (x, f, g) in enumerate(rows):
        check(all(isinstance(s, (int, F)) for s in (*x, f, *g)), "inexact data")
        check(dot(g, g) <= 1, ("slope norm", i))
        if evaluator is not None:
            check(evaluator(x) == f, ("value", i))
        base = f - dot(g, x)
        for j, (y, v, _) in enumerate(rows):
            check(base + dot(g, y) <= v, ("support", i, j))
    return len(rows) ** 2


def must_reject(rows, why, **kwargs):
    try:
        audit(rows, **kwargs)
    except AssertionError:
        return
    raise AssertionError("missed invalid transcript " + why)


def circle(t):
    t = F(t)
    return ((1 - t * t) / (1 + t * t), 2 * t / (1 + t * t))


def exposure_test(n=35):
    # All n linearly independent rows are exposed by a two-dimensional plane.
    vs = [circle(F(i, n + 1)) for i in range(n)]
    rows = [mul(F(1, 2), v) + tuple(F(j == i, 2) for j in range(n)) for i, v in enumerate(vs)]
    planes = [(mul(s, v), 0) for v in rows for s in (1, -1)]
    queries = [v + (0,) * n for v in vs]
    records = [affine_reply(planes, x) for x in queries]
    for i, (x, f, g) in enumerate(records):
        check(g == rows[i] and f == F(1, 2), "wrong row exposed")
        check(sum(dot(a, x) == f for a, _ in planes) == 1, "tie")
    return audit(records, ((0,) * (n + 2), 0), lambda x: max(abs(dot(x, a)) for a in rows))


def exact_difference_test():
    H = ((F(1, 2), F(1, 4)), (F(1, 4), F(1, 2)))

    def grad(x):
        return tuple(dot(row, x) for row in H)

    x, y = (F(1, 2), 0), (0, 1)
    xx = [x]
    for j in (5, 60, 300, 1200):
        h = F(1, 2**j)
        z = add(x, mul(h, y))
        check(mul(1 / h, sub(grad(z), grad(x))) == grad(y), "difference")
        xx.append(z)
    # These local quadratic records admit a globally Lipschitz max-affine extension.
    return audit([(u, dot(grad(u), u) / 2, grad(u)) for u in xx], ((0, 0), 0))


def negative_tests():
    must_reject([((1,), 0, (0,)), ((2,), 2, (1,))], "late cut")
    must_reject([((0,), 0, (0,)), ((0,), F(1, 10**70), (0,))], "repeat")
    must_reject([((0,), 0, (F(100001, 100000),))], "slope norm")
    must_reject([((1,), 1, (1,))], "bad minimizer", minimizer=((0,), -1))
    must_reject([((1,), 1, (1,))], "wrong value", evaluator=lambda x: 0)
    must_reject([((0,), 0, (0,))], "witness outside", minimizer=((2,), 0))
    return 6


def polyhedral_test():
    rng = Random(422)
    planes = [((0, 0), 0)]
    for i in range(31):
        planes.append((circle(F(rng.randrange(-40, 40), 29)), -F(i % 5, 9)))
    records = []
    for x in product((0, -1, 1, F(1, 5), F(-2, 9), F(2**53, 3)), repeat=2):
        records.append(affine_reply(planes, x))
    records.extend(records[:4])
    total = audit(records, ((0, 0), 0), lambda x: max(b + dot(g, x) for g, b in planes))
    for i in range(4):
        bad = records.copy()
        x, f, g = bad[i]
        bad[i] = x, f - F(1, 10**100), g
        must_reject(bad, "sub-ulp mutation")
    return total


def sign(x):
    return (x > 0) - (x < 0)


def sign1(a, b, q):
    """Sign of a+b sqrt(q), using rationals only."""
    check(q >= 0, "negative radicand")
    if not b or not q:
        return sign(a)
    if not a or sign(a) == sign(b):
        return sign(b)
    return sign(a) * sign(a * a - b * b * q)


def sign2(a, b, q, c, r):
    """Sign of a+b sqrt(q)+c sqrt(r), allowing q and r to be dependent."""
    s = sign1(a, b, q)
    t = sign(c) * sign(r)
    if not s:
        return t
    if not t or s == t:
        return s
    return s * sign1(a * a + b * b * q - c * c * r, 2 * a * b, q)


class Cut:
    """Support l(z)=b + (a + sqrt(q)*u) dot z, plus optional sqrt(q) offset."""

    def __init__(self, kind, a, b=0, u=None, q=0, extra=0):
        self.kind, self.a, self.b = kind, tuple(a), b
        self.u = (0,) * len(a) if u is None else tuple(u)
        self.q, self.extra = q, extra
        check(q >= 0, "radicand")
        check(all(isinstance(v, (int, F)) for v in (*self.a, *self.u, b, q, extra)), "inexact cut")
        self.linear = [(i, c) for i, c in enumerate(a) if c]
        self.root = [(i, c) for i, c in enumerate(self.u) if c]

    def at(self, x):
        check(len(x) == len(self.a), "cut length")
        return (
            self.b + sum(c * x[i] for i, c in self.linear),
            self.extra + sum(c * x[i] for i, c in self.root),
            self.q,
        )

    def check_norm(self):
        check(
            sign1(
                dot(self.a, self.a) + self.q * dot(self.u, self.u) - 1,
                2 * dot(self.a, self.u),
                self.q,
            )
            <= 0,
            ("Lipschitz", self.kind),
        )


def cmp(a, b):
    f, g, q = a
    h, j, r = b
    return sign2(f - h, g, q, -j, r)


def maximum(choices, x):
    cut = choices[0]
    val = cut.at(x)
    for other in choices[1:]:
        ov = other.at(x)
        if cmp(ov, val) > 0:
            val, cut = ov, other
    return val, cut


def audit_surd(entries, evaluator):
    for i, (x, val, cut) in enumerate(entries):
        cut.check_norm()
        check(cmp(cut.at(x), val) == 0, ("own support", i))
        final, final_cut = evaluator(x)
        check(cmp(val, final) == 0, ("exact completed value", i, cut.kind))
        check(len(cut.a) == len(final_cut.a), "slope lengths")
        for l, (a, b, c, d) in enumerate(zip(cut.a, cut.u, final_cut.a, final_cut.u)):
            check(
                sign2(a - c, b, cut.q, -d, final_cut.q) == 0,
                ("completed tie rule slope", i, l, cut.kind, final_cut.kind),
            )
        for j, (y, target, _) in enumerate(entries):
            check(cmp(cut.at(y), target) <= 0, ("all-pair check", i, j, cut.kind))
    return len(entries) ** 2


def support(y, j, tau):
    """Return p = u + sqrt(q)*v attaining the support of a capped Euclidean ball.
    Coordinates are in the orthonormal frame v_1,...,v_N,extended to a basis.
    The multiplier identity below independently certifies the exact optimum.
    """
    n = len(y)
    active = set()
    while True:
        v = tuple(F(0) if i in active else c for i, c in enumerate(y))
        remaining = 1 - len(active) * tau * tau
        check(remaining >= 0, "too many caps")
        q = F(remaining, dot(v, v)) if dot(v, v) else F(0)
        violated = {i for i in range(j) if v[i] * v[i] * q > tau * tau}
        if not violated:
            break
        active.update(violated)
    u = tuple(sign(c) * tau if i in active else F(0) for i, c in enumerate(y))
    check(dot(u, v) == 0 and dot(u, u) + q * dot(v, v) <= 1, "primal norm")
    check(not q or dot(u, u) + q * dot(v, v) == 1, "sphere complementary slackness")
    for i in range(n):
        if i < j:
            check(u[i] ** 2 + q * v[i] ** 2 <= tau * tau, "primal cap")
        if i in active:
            check(u[i] * y[i] >= 0 and abs(u[i]) == tau, "cap orientation")
            check(not q or q * y[i] * y[i] >= tau * tau, "dual cap multiplier")
        else:
            check(v[i] == y[i] and u[i] == 0, "dual stationarity")
    return u, v, q


class GraphExample:
    """Control with a single capped support and fixed rational data."""

    def __init__(self):
        self.N, self.L, self.n, self.r = 16, 8, 18, 3
        self.a, self.tau, self.eta = F(1, 16), F(1, 56), F(1, 10**8)
        self.sigma = F(1, 10**20)
        self.h = 8 * self.tau
        self.offsets = [
            8 * (i + 1) * self.eta + (i // self.L) * 4 * self.tau * self.h for i in range(self.N)
        ]
        rng = Random(1841)
        self.A = [tuple(F(rng.randrange(-5, 6), 105) for _ in range(self.n)) for _ in range(self.r)]
        self.zero = (0,) * (self.n + self.r)
        check(self.h > 2 * self.a and self.offsets[-1] < self.a / 2, "scale separation")
        check(sum(dot(a, a) for a in self.A) <= F(1, 4), "matrix Frobenius")

    def on_graph(self, y):
        return tuple(y) + tuple(dot(a, y) for a in self.A)

    def oracle(self, x, j, completed=False, known=None, all_choices=False):
        y = x[: self.n]
        half, t = F(1, 2), self.sigma / 2
        choices = [Cut("zero", self.zero)]
        if dot(x, x):
            choices.append(Cut("radial", self.zero, -half / 2, mul(half, x), F(1, dot(x, x))))
        for i, row in enumerate(self.A):
            if known is not None and i not in known:
                continue
            shift = self.shifts[i] if hasattr(self, "shifts") else 0
            g = mul(-1, row) + tuple(int(i == k) for k in range(self.r))
            for s in (half, -half):
                choices.append(Cut("graph", mul(s, g), -half * shift))
        for i in range(j):
            g = tuple(-t if k == i else 0 for k in range(len(x)))
            choices.append(
                Cut(
                    "facet",
                    mul(self.weight(i), g),
                    t * self.weight(i) * (self.height(i) - self.offsets[i]),
                )
            )
            if getattr(self, "one_sided", False):
                choices.append(
                    Cut(
                        "reverse",
                        mul(-self.weight(i), g),
                        -t * self.weight(i) * (self.height(i) + self.offsets[i]),
                    )
                )
        choices.extend(self.wall_cuts(y, j, completed, t))
        return choices if all_choices else maximum(choices, x)

    def height(self, i):
        return self.a

    def weight(self, i):
        return F(1)

    def wall_cuts(self, y, j, completed, t):
        return [self.wall_cut(y, j if completed else j - 1, t)]

    def wall_cut(self, y, j, t):
        u, v, q = support(y, j, self.tau)
        return Cut("wall", mul(t, u) + (0,) * self.r, -t * self.h, mul(t, v) + (0,) * self.r, q)

    def eligible(self, x, j):
        y = x[: self.n]
        if dot(x, x) > 1 or max(abs(e) for e in sub(x, self.on_graph(y))) > 2 * self.sigma:
            return True
        w2 = dot(y[j - 1 :], y[j - 1 :])
        for i in range(j - 1, self.N):
            if i // self.L == (j - 1) // self.L:
                if abs(y[i]) > 2 * self.eta:
                    return False
            elif y[i] * y[i] > self.tau * self.tau * w2:
                return False
        return True


def graph_tests(ex, grouped=False):
    from collections import Counter

    entries, kinds = [], Counter()

    def push(x, j):
        check(ex.eligible(x, j), ("query condition", j))
        val, cut = ex.oracle(x, j)
        kinds[cut.kind] += 1
        entries.append((x, val, cut))

    rng = Random(2035589)
    for j in range(1, ex.N + 1):
        for w in (0, ex.h / 2, ex.h, 2 * ex.h, F(1, 3), F(1001, 2000)):
            y = [F(0)] * ex.n
            y[-1] = w
            for i in range(ex.N):
                s = rng.choice([-1, 1])
                if i < j - 1:
                    y[i] = ex.a if w != ex.h else s * ex.a
                elif i // ex.L == (j - 1) // ex.L:
                    y[i] = s * 2 * ex.eta
                else:
                    y[i] = s * ex.tau * w
            if grouped and w == ex.h / 2:
                for ii in range(j - 1):
                    y[ii] = F((ii % 4) - 2, 25)
            if grouped and w == 2 * ex.h:
                for ii in range(j - 1):
                    y[ii] = F(1, 10) if ii % 4 < 2 else -F(1, 10)
            x = ex.on_graph(y)
            push(x, j)
            if w == ex.h:
                for shift in (ex.sigma / 100, 2 * ex.sigma, 3 * ex.sigma):
                    push(x[:-1] + (x[-1] + shift,), j)
        for _ in range(2):
            x = tuple(F(rng.randint(-40, 40), 173) for _ in ex.zero)
            push(x, j)
        push(ex.zero, j)
        push((F(10**30),) + (0,) * (len(ex.zero) - 1), j)
    ystar = (ex.a,) * ex.N + (0,) * (ex.n - ex.N)
    z = ex.on_graph(ystar)
    check(dot(z, z) <= 1 and cmp(ex.oracle(z, ex.N, True)[0], (0, 0, 0)) == 0, "minimum")
    entries.append((z, (0, 0, 0), Cut("min", ex.zero)))
    kinds["zero"] += 1
    check(
        all(
            kinds[i]
            for i in ("zero", "radial", "facet", "group wall" if grouped else "wall", "graph")
        ),
        "branch coverage",
    )
    total = audit_surd(entries, lambda x: ex.oracle(x, ex.N, True))
    # Disabling the future-direction restriction exposes both kinds of leakage.
    bad = ex.on_graph((0,) * 8 + (-ex.a,) + (0,) * (ex.n - 9))
    check(
        not ex.eligible(bad, 1) and cmp(ex.oracle(bad, 1)[0], ex.oracle(bad, ex.N, True)[0]) < 0,
        "facet leakage",
    )
    bad = ex.on_graph((F(2, 5),) + (0,) * (ex.n - 1))
    check(
        not ex.eligible(bad, 1) and cmp(ex.oracle(bad, 1)[0], ex.oracle(bad, ex.N, True)[0]) > 0,
        "wall leakage",
    )
    return total, dict(kinds)


class GroupedExample(GraphExample):
    """Exact active set search for intersection of a ball and prefix strips.
    Each putative solution independently passes sufficient KKT conditions.
    """

    def __init__(self):
        super().__init__()
        self.L = 4
        self.J = 4
        self.tau = F(1, 200)
        self.B = F(1, 3)
        self.delta = 2 * self.eta / self.a
        self.h = 2 * self.a * self.J * (self.B + self.L * self.delta)
        self.offsets = [
            8 * (i + 1) * self.eta + (i // self.L) * 4 * self.tau * self.h for i in range(self.N)
        ]
        self.wall_cases = set()
        check(self.h > 2 * self.a and self.offsets[-1] < self.a / 2, "group scales")

    def cap(self, i):
        return self.B + (i % self.L + 1) * self.delta

    def eligible(self, x, j):
        if not super().eligible(x, j):
            return False
        if (
            dot(x, x) > 1
            or max(abs(e) for e in sub(x, self.on_graph(x[: self.n]))) > 2 * self.sigma
        ):
            return True
        y = x[: self.n]
        w2 = dot(y[j - 1 :], y[j - 1 :])
        for i in range(((j - 1) // self.L + 1) * self.L, self.N):
            check(sum(y[(i // self.L) * self.L : i + 1]) ** 2 <= self.B**2 * w2, "future sums")
        return True

    def projection(self, y, j, rho=None):
        rho = self.a if rho is None else rho
        active = {}
        seen = set()
        while True:
            state = tuple(sorted(active.items()))
            check(state not in seen, "cycle in active sets")
            seen.add(state)
            u, v = [F(0)] * self.n, list(y)
            # The span of active prefix normals has a basis of disjoint intervals.
            for start in range(0, j, self.L):
                left, target = start, F(0)
                for i in range(start, min(start + self.L, j)):
                    if i not in active:
                        continue
                    nxt = self.cap(i) * active[i]
                    avg = F(sum(y[left : i + 1]), i + 1 - left)
                    for m in range(left, i + 1):
                        u[m] = (nxt - target) / (i + 1 - left)
                        v[m] -= avg
                    left, target = i + 1, nxt
            u, v = tuple(u), tuple(v)
            c0 = dot(u, u)
            check(c0 < 1 and dot(u, v) == 0, ("bad test face", state))
            q = 1 / rho**2
            if dot(v, v):
                q = min(q, (1 - c0) / dot(v, v))
            # Solution p = u+sqrt(q)*v; radial normal multiplier 1/sqrt(q)-rho.
            check(c0 + q * dot(v, v) <= 1 and q * rho**2 <= 1, "ball dual/primal")
            check(q * rho**2 == 1 or c0 + q * dot(v, v) == 1, "radial slackness")
            # Recover cap multipliers for sqrt(q)*(y-v) - u by successive differences.
            d = sub(y, v)
            drop = None
            for i in range(self.n):
                advance = i + 1 < j and (i + 1) % self.L
                aa = -u[i] + (u[i + 1] if advance else 0)
                bb = d[i] - (d[i + 1] if advance else 0)
                sg = sign1(aa, bb, q)
                if i not in active:
                    check(sg == 0, "free-coordinate stationarity")
                elif sg * active[i] < 0:
                    drop = i
                    break
            if drop is not None:
                del active[drop]
                continue
            new = []
            for i in range(j):
                start = i // self.L * self.L
                ca, cb = sum(u[start : i + 1]), sum(v[start : i + 1])
                for s in (1,) if getattr(self, "one_sided", False) else (-1, 1):
                    val = (s * ca - self.cap(i), s * cb, q)
                    sg = sign1(*val)
                    if active.get(i) == s:
                        check(sg == 0, "strip slackness")
                    if sg > 0:
                        new.append((val, i, s))
            if not new:
                if getattr(self, "one_sided", False):
                    check(all(z == 1 for z in active.values()), "one-sided face")
                    # Check y=lambda p + sum mu_i S_i by telescoping the
                    # coefficients of 1 and sqrt(q) in sqrt(q) times each side.
                    for start in range(0, j, self.L):
                        end = min(j, start + self.L)
                        totals = [F(0), F(0)]
                        for i in range(end - 1, start - 1, -1):
                            if i in active:
                                totals[0] += -u[i] + (u[i + 1] if i + 1 < end else 0)
                                totals[1] += d[i] - (d[i + 1] if i + 1 < end else 0)
                            check(
                                sign1(totals[0] + u[i], totals[1] - d[i], q) == 0,
                                "prefix multipliers do not telescope",
                            )
                self.wall_cases.add((len(active), q * rho**2 == 1))
                return u, v, q
            worst = new[0]
            for row in new[1:]:
                if cmp(row[0], worst[0]) > 0:
                    worst = row
            _, i, s = worst
            check(i not in active, "duplicate constraint")
            active[i] = s

    def wall_cut(self, y, j, t):
        u, v, q = self.projection(y, j)
        norm2 = dot(u, u) + q * dot(v, v)
        return Cut(
            "group wall",
            mul(t, u) + (0,) * self.r,
            -t * (self.h + self.a * norm2 / 2),
            mul(t, v) + (0,) * self.r,
            q,
        )


def potential_test():
    # Greedy sign on a rational multiplicative potential with history-dependent
    # unsigned candidates, evaluated at both children of the current prefix.
    rng = Random(772706)
    n, L = 42, 256
    sums = [0] * n
    q = F(9, 8)

    def potential(z):
        return sum(q**s + q ** (-s) for s in z)

    old = potential(sums)
    worst = 0
    for i in range(L):
        v = [rng.choice((-1, 1)) for _ in range(n)]
        v[i % n] = 1 if sums[(i + 1) % n] > 0 else -1
        candidates = [add(sums, v), sub(sums, v)]
        costs = [potential(z) for z in candidates]
        check(sum(costs) == (q + 1 / q) * old, "signed mean")
        t = costs.index(min(costs))
        sums, old = candidates[t], costs[t]
        worst = max(worst, max(map(abs, sums)))
        check(old <= 2 * n * ((q + 1 / q) / 2) ** (i + 1), "prefix potential")
    check(q**worst <= 2 * n * ((q + 1 / q) / 2) ** L, "margin")
    return worst


class FixedExample(GroupedExample):
    """Individual strips, penalized support, nonzero present correlation."""

    def __init__(self):
        super().__init__()
        self.L = 1
        self.J = self.N
        self.tau = F(1, 2000)
        self.B, self.delta = self.tau, F(0)
        self.h = 2 * self.a
        self.offsets = [8 * (i + 1) * self.a * self.tau for i in range(self.N)]
        check(self.offsets[-1] <= F(8, 100) * self.a, "fixed offsets")

    def eligible(self, x, j):
        if self.public(x):
            return True
        y = x[: self.n]
        w2 = dot(y[j - 1 :], y[j - 1 :])
        return all(
            max(abs(y[i]) - 2 * self.eta, 0) ** 2 <= self.tau**2 * w2 / 4
            for i in range(j - 1, self.N)
        )

    def public(self, x):
        return (
            dot(x, x) > 1
            or max(abs(t) for t in sub(x, self.on_graph(x[: self.n]))) > 2 * self.sigma
        )


class GeometricExample(FixedExample):
    """Weighted residual walls on individual directions or groups of four.

    The latter use prefix sums and lag-dependent tolerances. Coordinates
    start at zero, calls at one. All numerical parameters are illustrative.
    """

    def __init__(self, grouped):
        super().__init__()
        self.grouped = grouped
        self.L = 4 if grouped else 1
        self.J = self.N // self.L
        self.rho = F(1, 10**5)
        self.eta, self.zeta = F(1, 10**16), F(1, 10**8)
        self.H = 2 if grouped else 1
        self.C = F(2) if grouped else F(1)
        self.B = self.C**2 * self.tau / self.H
        self.delta = 2 * self.zeta if grouped else F(0)
        self.beta = self.C * self.tau / self.H
        self.b, self.s = 1 - 4 * self.beta, 1 - 20 * self.beta
        self.gamma = F(1, 10**6)
        self.offsets = [self.height(i) * (i % self.L) * self.gamma for i in range(self.N)]
        check(self.B + self.L * self.delta < self.C * (1 - self.b), "geometric sum")
        check(2 * self.eta <= self.rho * self.zeta, "penalty margin")
        check(self.rho < self.height(self.N - 1) * self.beta, "wall margin")
        check(self.N * self.gamma < self.beta, "within-group loss")

    def height(self, i):
        return self.a * self.b ** (i // self.L)

    def weight(self, i):
        return self.s ** (i // self.L)

    def eligible(self, x, j):
        if self.public(x):
            return True
        y = x[: self.n]
        w2 = dot(y[j - 1 :], y[j - 1 :])
        for i in range(j - 1, self.N):
            recent = self.grouped and (i // self.L == (j - 1) // self.L)
            lag = i // self.L - (j - 1) // self.L
            c = (
                self.zeta
                if recent
                else (self.tau * min(1, F(lag, self.H)) if self.grouped else self.tau / 2)
            )
            if max(abs(y[i]) - 2 * self.eta, 0) ** 2 > c * c * w2:
                return False
            if (
                not recent
                and self.grouped
                and sum(y[(i // self.L) * self.L : i + 1]) ** 2 > self.B**2 * w2
            ):
                return False
        return True

    def wall_cuts(self, y, j, completed, t):
        # The start of each group determines a different orthogonal complement.
        # Project out its prefix by setting both the input and those dual
        # coordinates to zero. All strips of earlier groups then hold strictly.
        for left in range(0, j, self.L):
            yr = (F(0),) * left + tuple(y[left:])
            u, v, q = self.projection(yr, j if completed else j - 1, self.rho)
            check(not any(u[:left]) and not any(v[:left]), "prefix removed")
            norm2 = dot(u, u) + q * dot(v, v)
            scale = t * self.weight(left) / self.C
            yield Cut(
                "geometric wall",
                mul(scale, u) + (0,) * self.r,
                -scale * (self.C * self.height(left) + self.rho * norm2 / 2),
                mul(scale, v) + (0,) * self.r,
                q,
            )


def stronger_tests(ex):
    from collections import Counter

    geo = isinstance(ex, GeometricExample)
    grouped = geo and ex.grouped
    rng = Random(90341)
    entries, kinds = [], Counter()

    def push(x, j):
        check(ex.eligible(x, j), ("unexpected residual", j))
        val, cut = ex.oracle(x, j)
        kinds[cut.kind] += 1
        entries.append((x, val, cut))

    for j in range(1, ex.N + 1):
        a = ex.height(j - 1)
        switch = 2 * ex.C * a if geo else 4 * a
        for w in (F(0), a / 2, switch - F(1, 10**12), switch, switch + F(1, 10**12), F(12, 25)):
            y = [F(0)] * ex.n
            y[-1] = w
            for i in range(ex.N):
                if i < j - 1:
                    y[i] = ex.height(i)
                    if w == a / 2 and i % 3 == 1:
                        y[i] *= -1
                else:
                    lag = i // ex.L - (j - 1) // ex.L
                    mag = ex.tau * w / 2 if not grouped else ex.tau * w * min(1, F(lag, ex.H))
                    if grouped and i // ex.L == (j - 1) // ex.L:
                        mag = ex.zeta * w
                    sgn = 1 if i == j - 1 else rng.choice((-1, 1))
                    if grouped and lag > 0:
                        sgn = 1 if i % 2 else -1
                    y[i] = sgn * (mag + (0 if grouped and lag > 0 else 2 * ex.eta))
            x = ex.on_graph(y)
            push(x, j)
            if w == switch:
                for shift in (ex.sigma / 100, 2 * ex.sigma, 3 * ex.sigma):
                    push(x[:-1] + (x[-1] + shift,), j)
        push(ex.zero, j)
        push((F(10**12),) + (0,) * (len(ex.zero) - 1), j)
    ystar = tuple(ex.height(i) for i in range(ex.N)) + (0,) * (ex.n - ex.N)
    z = ex.on_graph(ystar)
    check(dot(z, z) <= F(1, 4) and cmp(ex.oracle(z, ex.N, True)[0], (0, 0, 0)) == 0, "optimum")
    entries.append((z, (0, 0, 0), Cut("min", ex.zero)))
    kinds["zero"] += 1
    check(
        all(
            kinds[kind]
            for kind in (
                "zero",
                "radial",
                "facet",
                "graph",
                "geometric wall" if geo else "group wall",
            )
        ),
        "coverage",
    )
    pairs = audit_surd(entries, lambda x: ex.oracle(x, ex.N, True))
    for i, desired in ((1, -1), (0, 1)):
        y = [F(0)] * ex.n
        y[i] = -ex.a if i else F(2, 5)
        x = ex.on_graph(y)
        check(
            not ex.eligible(x, 1)
            and cmp(ex.oracle(x, 1)[0], ex.oracle(x, ex.N, True)[0]) == desired,
            "leakage when correlation test is disabled",
        )
    return pairs, dict(kinds)


class ShiftedExample(GeometricExample):
    """Shifted rows, enlarged caps, and two translated smooth averages."""

    def __init__(self, grouped):
        super().__init__(grouped)
        self.shifts = tuple(self.sigma * t / 32 for t in (4, 5, 7))
        self.radius = self.sigma / 2**120
        check(self.r == len(self.shifts), "shift count")

    def cap(self, i):
        return 3 * self.B / 2 + (i % self.L + 1) * self.delta

    def close_rows(self, x):
        err = sub(x, self.on_graph(x[: self.n]))[self.n :]
        vals = [abs(a) - b for a, b in zip(err, self.shifts)]
        return tuple(j for j, v in enumerate(vals) if v >= max(vals) - 4 * self.radius)

    def analytic_smooth(self, x, j, completed=False):
        # Each translated component has a radial kernel with mean equal
        # to its center. Certify an entire ball on which one affine
        # function uniquely wins. Then its exact average is its value
        # at that center. No numerical convolution is performed.
        r = self.radius
        known = None if completed else self.close_rows(x)
        grad, offset = self.zero, F(0)
        faces = []
        for s in (-1, 1):
            dx = [0] * len(x)
            dx[self.n] = s * r / 3
            t = add(x, dx)
            candidates = self.oracle(t, j, completed, known, True)
            val, best = maximum(candidates, t)
            check(best.kind in ("graph", "zero", "facet") and best.q == 0, "affine lobe")
            best.check_norm()
            for alt in candidates:
                if alt is best:
                    continue
                # A radial term with the origin as center has no chosen
                # normal. Here the shifted centers are all nonzero.
                av = alt.at(t)
                if alt.kind == best.kind == "graph":
                    delta = sub(best.a, alt.a)
                    gap = val[0] - av[0]
                    check(
                        gap > 0 and gap**2 > dot(delta, delta) * (r / 6) ** 2, "graph face margin"
                    )
                else:
                    check(cmp(val, (av[0] + r / 3, av[1], av[2])) > 0, "nonlinear lobe margin")
            grad = add(grad, mul(F(1, 2), best.a))
            offset += (best.b + dot(best.a, dx)) / 2
            faces.append(best.kind)
        c = 100 * r
        q = F(1, 1 + dot(x, x))
        tangent = Cut(
            "smooth",
            mul(1 / (1 + c), grad),
            (offset - c) / (1 + c),
            mul(c / (1 + c), x),
            q,
            c / (1 + c),
        )
        value = ((offset + dot(x, grad) - c) / (1 + c), c / ((1 + c) * q), q)
        check(cmp(value, tangent.at(x)) == 0, ("smooth tangent", faces))
        return value, tangent


def shifted_tests(grouped):
    ex = ShiftedExample(grouped)
    r = ex.radius
    smooth, local = [], []
    known_sizes = set()
    ties = 0
    kinds = set()
    for j in (1, 2, 5, 8, 11, 15, 16):
        prefix = tuple(ex.height(i) if i < j - 1 else F(0) for i in range(ex.n))
        x0 = ex.on_graph(prefix)
        smooth.append((x0, *ex.analytic_smooth(x0, j)))
        for factor in (-1, 1):
            for dev in (0, r / 32, -r / 32, 9 * r):
                x = list(x0)
                for l, sgn in enumerate((factor, -factor)):
                    x[ex.n + l] += sgn * (3 * ex.sigma / 2 + ex.shifts[l] + (dev if l == 0 else 0))
                x = tuple(x)
                check(ex.eligible(x, j), "center inadmissible")
                known = ex.close_rows(x)
                known_sizes.add(len(known))
                ties += dev == 0
                val, slope = ex.analytic_smooth(x, j)
                if dev == 0:
                    check(slope.a[ex.n] and slope.a[ex.n + 1], "a tie must average both rows")
                smooth.append((x, val, slope))
                for axis in (0, ex.n, ex.n + 1):
                    y = list(x)
                    y[axis] += factor * r
                    y = tuple(y)
                    value, cut = ex.oracle(y, j, False, known)
                    local.append((y, value, cut))
                    kinds.add(cut.kind)
        for w in (0, 2 * ex.C * ex.height(j - 1), F(2, 5)):
            yy = list(prefix)
            yy[-1] = w
            if grouped and j <= 4:
                # Saturate a future prefix centered on a group boundary.
                yy[4] = ex.B * w / 4
                yy[5] = ex.B * w / 4
                yy[6] = ex.B * w / 4
                yy[7] = ex.B * w / 4
            center = ex.on_graph(yy)
            check(ex.eligible(center, j), "wall center")
            known = ex.close_rows(center)
            for axis in (j - 1, ex.N - 1):
                y = list(center)
                y[axis] += r
                y = tuple(y)
                val, cut = ex.oracle(y, j, False, known)
                local.append((y, val, cut))
                kinds.add(cut.kind)
    yplus = tuple(9 * ex.height(i) / 8 if i < ex.N else 0 for i in range(ex.n))
    xplus = ex.on_graph(yplus)
    check(dot(xplus, xplus) < F(1, 4), "strictly feasible point")
    local.append((xplus, (0, 0, 0), Cut("zero", ex.zero)))
    smooth.append((xplus, *ex.analytic_smooth(xplus, ex.N, True)))
    check(known_sizes == {1, 2} and kinds == {"graph", "facet", "geometric wall"}, "local coverage")
    pp = audit_surd(local, lambda x: ex.oracle(x, ex.N, True))
    ss = audit_surd(smooth, lambda x: ex.analytic_smooth(x, ex.N, True))
    return pp, ss, ties


class RepeatedFrames(GeometricExample):
    """Translate and rotate several complete frames inside the same graph."""

    def __init__(self, grouped):
        super().__init__(grouped)
        self.setup_frames()

    def setup_frames(self):
        self.E = 3
        self.sigma = F(1, 2**384)
        self.ratio = F(1, 2**32)
        self.slack = F(1, 2**16)
        self.centers = [self.zero[: self.n]]
        self.perms = []
        self.signs = []
        optimum = tuple(self.height(i) if i < self.N else F(0) for i in range(self.n))
        rng = Random(83018)
        for e in range(self.E):
            perm = list(range(self.n))
            rng.shuffle(perm)
            self.perms.append(perm)
            self.signs.append([rng.choice((-1, 1)) for _ in perm])
            self.centers.append(self.world(e, optimum))
        check(all(dot(c, c) < F(1, 9) for c in self.centers), "center norm")
        check(
            all(self.local(e, self.centers[e + 1]) == optimum for e in range(self.E)), "centering"
        )
        check(all(self.perms[i] != self.perms[i - 1] for i in range(1, self.E)), "rotations")

    def rotate(self, e, v):
        w = [F(0)] * self.n
        for i, k in enumerate(self.perms[e]):
            w[k] = self.signs[e][i] * v[i]
        return tuple(w)

    def world(self, e, v):
        return add(self.centers[e], mul(self.ratio**e, self.rotate(e, v)))

    def local(self, e, y):
        d = sub(y, self.centers[e])
        return tuple(self.signs[e][i] * d[k] / self.ratio**e for i, k in enumerate(self.perms[e]))

    def transformed(self, e, cut):
        t = self.ratio**e
        c = self.centers[e]
        g = mul(t, self.rotate(e, cut.a))
        v = mul(t, self.rotate(e, cut.u))
        return Cut(
            (e, cut.kind),
            g + (0,) * self.r,
            t * t * (cut.b - self.sigma * self.slack / 2) - dot(g, c),
            v + (0,) * self.r,
            cut.q,
            t * t * cut.extra - dot(v, c),
        )

    def entire(self, x, frame=None, stage=None):
        public = self.oracle(x, 1, False, None, True)
        cuts = [c for c in public if c.kind in ("zero", "radial", "graph")]
        y = x[: self.n]
        for e in range(self.E if frame is None else frame + 1):
            u = self.local(e, y)
            prefix = stage if e == frame else self.N
            local = self.oracle(u + (0,) * self.r, prefix, e != frame, None, True)
            n2 = dot(u, u)
            slope = self.sigma * (F(5, 4) if hasattr(self, "cols") else 1)
            wall = Cut(
                "local radial",
                self.zero,
                -slope / 3,
                mul(slope, u) + (0,) * self.r,
                1 / n2 if n2 else 0,
            )
            local = [wall] + [
                c
                for c in local
                if c.kind in ("facet", "geometric wall", "zero norm", "marked norm")
            ]
            # The exact unscaled optimum for this frame alone, then
            # the affine change of variables. Check the transformed
            # value independently of the eventual global winner.
            val, cut = maximum(local, u + (0,) * self.r)
            active = self.transformed(e, cut)
            t2 = self.ratio ** (2 * e)
            wanted = (t2 * (val[0] - self.sigma * self.slack / 2), t2 * val[1], val[2])
            check(cmp(wanted, active.at(x)) == 0, "translated support")
            cuts.append(active)
        return maximum(cuts, x)


def repeated_tests(grouped, with_norm=False):
    ex = NormFrames() if with_norm else RepeatedFrames(grouped)
    records = []
    active = set()
    repeat = 0
    guards = 0
    for e in range(ex.E):

        def send(y, j, shift=0, e=e):
            nonlocal repeat, guards
            x = ex.on_graph(y)
            x = x[:-1] + (x[-1] + shift,)
            val, cut = ex.entire(x, e, j)
            if isinstance(cut.kind, tuple):
                active.add(cut.kind[0])
                guards += cut.kind[1] == "local radial"
                repeat += cut.kind[0] < e
            check(cmp(val, (ex.sigma * ex.ratio ** (2 * e) / 2**11, 0, 0)) > 0, "frame gap")
            records.append((x, val, cut))

        for j in (1, 6, ex.N - 1, ex.N):
            u = [ex.height(i) if i < j - 1 else F(0) for i in range(ex.n)]
            for t in (F(0), 2 * ex.C * ex.height(j - 1), F(1, 2), F(5, 4)):
                if with_norm:
                    u = add(u, mul(t, ex.marks[j - 1][0]))
                else:
                    u[-1] = t
                    if t <= 1:
                        check(ex.eligible(ex.on_graph(u), j), "invalid local probe")
                y = ex.world(e, u)
                send(y, j)
                if t == 0:
                    send(y, j, 4 * ex.sigma)
            if e and j == 1:
                send(ex.centers[0], j)
        send((F(3),) + (0,) * (ex.n - 1), ex.N)
    opt = ex.on_graph(ex.centers[-1])
    check(dot(opt, opt) < F(1, 4) and cmp(ex.entire(opt)[0], (0, 0, 0)) == 0, "shared optimum")
    records.append((opt, (0, 0, 0), Cut("minimum", ex.zero)))
    check(active == set(range(ex.E)) and repeat and guards, "repeated frames coverage")
    return audit_surd(records, ex.entire), repeat, guards


class BundleExample(GeometricExample):
    """Two-dimensional marks with an overlapping pair at a group boundary.
    The matrix at the overlap has a nonzero error off its marked space.
    """

    def __init__(self, normalized=False):
        super().__init__(True)
        self.k = 4
        self.N, self.L, self.J, self.H = 12, 4, 3, 1
        self.n = 3 * self.N + 2
        self.C, self.tau = F(2), F(1, 1000)
        self.B, self.beta = 2 * self.tau, 4 * self.tau
        self.gamma, self.eta = F(1, 10**6), F(1, 10**18)
        self.rho = F(1, 10**10)
        self.b, self.s = 1 - 4 * self.beta, 1 - 20 * self.beta
        self.offsets = [self.height(i) * (i % self.L) * self.gamma for i in range(self.N)]
        self.one_sided = normalized
        if normalized:
            self.b = self.s = F(1)
            self.C = 1 + 100 * self.J * self.B
            self.rho = self.C * self.a
            self.alpha = F(1, 10**7)
            self.eta = self.alpha * self.a
            self.delta = 8 * self.alpha / self.C
            gp = 2 * self.tau**2 / self.B
            self.offsets = [
                self.a * (32 * self.alpha * (i + 1) + 16 * gp * self.C * (i // self.L))
                for i in range(self.N)
            ]
            check(self.offsets[-1] <= self.a / 4, "normalized bundle offsets")
        rng = Random(490311)
        self.A = [tuple(F(rng.randrange(-4, 5), 120) for _ in range(self.n)) for _ in range(self.r)]
        self.zero = (0,) * (self.n + self.r)
        check(sum(dot(a, a) for a in self.A) <= F(1, 4), "bundle graph norm")
        self.e = [tuple(int(q == i) for q in range(self.n)) for i in range(self.n)]
        ca, sa = circle(F(1, 4))
        cb, sb = circle(self.tau / 2)
        self.marks, self.cols = [], []
        t = self.B * 8
        for i in range(self.N):
            W, M = [], []
            for l in range(2):
                coord = self.N + 2 * i + l
                w = self.e[coord]
                extra = self.e[-1 - l]
                if i == 0:
                    tangent = add(mul(F(3, 5), w), mul(F(4, 5), extra))
                    z = sub(mul(cb, tangent), mul(sb, self.e[self.L + l]))
                    w = add(mul(ca, self.e[coord + 2 * self.L]), mul(sa, z))
                W.append(w)
                m = mul(t / (sa * cb * F(3, 5)) if i == 0 else t, self.e[coord])
                if i == self.L:
                    m = add(m, mul(self.tau / 2, extra))
                M.append(m)
            self.marks.append(W)
            self.cols.append(M + [(0,) * self.n] * 2)
        check(0 < sb < self.tau and ca * self.B + sa * sb > self.B, "strict future excess")
        for i, W in enumerate(self.marks):
            M = self.cols[i]
            check(
                len(W) < self.k
                and all(dot(a, b) == (u == v) for u, a in enumerate(W) for v, b in enumerate(W)),
                "orthonormal marks",
            )
            check(all(dot(y, v) == 0 for y in W for v in self.e[:i]), "mark off v prefix")
            check(
                all(dot(y, m) == 0 for y in W for row in self.cols[:i] for m in row),
                "mark off enlarged prefix",
            )
            check(
                all(dot(m, m) <= 4 and not any(m[: self.N]) for m in M)
                and sum(dot(m, m) for m in M) <= 4,
                "column norms and minimizer",
            )
            check(
                all(
                    dot(m, w) == (t if l == j else 0)
                    for j, m in enumerate(M)
                    for l, w in enumerate(W)
                ),
                "prescribed action",
            )
            for s in range(i):
                for y in self.marks[s]:
                    f = sub(y, self.project(i, y))
                    if i // self.L == s // self.L:
                        check(not y[i] and not any(dot(m, y) for m in M), "same group")
                    else:
                        check(y[i] ** 2 <= self.tau**2 * dot(f, f), "complement error v")
                        check(
                            all(dot(m, f) ** 2 <= self.tau**2 * dot(f, f) for m in M),
                            "complement error M",
                        )

    def wall_cuts(self, y, j, completed, t):
        if self.one_sided:
            return [NormalizedExample.wall_cut(self, y, j if completed else j - 1, t)]
        return super().wall_cuts(y, j, completed, t)

    def project(self, i, y):
        p = (0,) * self.n
        for w in self.marks[i]:
            p = add(p, mul(dot(w, y), w))
        return p

    def norm_cut(self, i, y, c):
        # A subgradient of the marked norm. The scalar value is computed
        # independently and checked against its supporting affine form.
        M = self.cols[i]
        z = tuple(dot(m, y) for m in M)
        r2 = dot(z, z)
        if not r2:
            return Cut("reverse zero norm" if c.kind == "reverse" else "zero norm", c.a, c.b)
        v = tuple(sum(z[l] * M[l][q] for l in range(self.k)) for q in range(self.n))
        t = self.sigma * self.weight(i) / 16
        cut = Cut(
            "reverse marked norm" if c.kind == "reverse" else "marked norm",
            c.a,
            c.b,
            mul(t, v) + (0,) * self.r,
            1 / r2,
        )
        x = y + (0,) * self.r
        check(cmp(cut.at(x), (c.at(x)[0], t, r2)) == 0, "seminorm value from its slope")
        return cut

    def oracle(self, x, j, completed=False, known=None, all_choices=False):
        pre = super().oracle(x, j, completed, known, True)
        choices = []
        i = 0
        for c in pre:
            if c.kind == "reverse":
                choices.append(self.norm_cut(i - 1, x[: self.n], c))
            elif c.kind != "facet":
                choices.append(c)
            else:
                choices.append(self.norm_cut(i, x[: self.n], c))
                i += 1
        check(i == j, "bundle count")
        return choices if all_choices else maximum(choices, x)


def bundle_tests(normalized=False):
    from collections import Counter

    ex = BundleExample(normalized)
    kinds, entries, larger = Counter(), [], 0
    for s in range(ex.N):
        a = ex.height(s)
        y0 = tuple(ex.height(i) if i < s else F(0) for i in range(ex.n))
        # Include true two-component seminorm values and zero arguments.
        for t1, t2 in ((1, 0), (-1, 1), (F(2, 3), F(3, 5))):
            Y = add(mul(t1, ex.marks[s][0]), mul(t2, ex.marks[s][1]))
            w2 = dot(Y, Y)

            def score(i, Y=Y):
                r2 = sum(dot(m, Y) ** 2 for m in ex.cols[i])
                return -Y[i], F(1, 8), r2

            check(cmp(score(s), (0, ex.B, w2)) == 0, "norm on current mark")
            for i in range(s + 1, ex.N):
                lag = i // ex.L - s // ex.L
                excess = 2 * ex.tau**2 / ex.B if lag else 0
                check(cmp(score(i), (0, ex.B + excess, w2)) <= 0, "angle comparison")
                larger += cmp(score(i), score(s)) > 0
                if lag:
                    f = sub(Y, ex.project(i, Y))
                    z = tuple(dot(Y, m) for m in ex.marks[i]) + (0, 0)
                    d = tuple(dot(f, m) for m in ex.cols[i])
                    check(dot(z, z) + dot(f, f) == w2, "orthogonal split")
                    check(dot(z, d) ** 2 <= dot(z, z) * ex.tau**2 * dot(f, f), "angle mixed term")
                    check(dot(d, d) <= ex.k * ex.tau**2 * dot(f, f), "angle quadratic term")
                    check(ex.k <= ex.L and ex.B**2 == ex.L * ex.tau**2, "angle scales")
                    if s == 0 and i == ex.L:
                        check(dot(z, d) > 0, "positive mixed term must be exercised")
                    check(
                        sum(Y[(i // ex.L) * ex.L : i + 1]) ** 2 <= ex.B**2 * w2, "group partial sum"
                    )
            for u in (0, a, 2 * ex.C * a, 3 * ex.C * a, F(51, 100)):
                y = add(y0, mul(u, Y))
                if t2 and u == a:
                    y = add(y, mul(ex.eta, ex.e[s]))
                if s >= 2 and u == 3 * ex.C * a and t1 == -1:
                    y = add(y, mul(F(1, 50), ex.e[ex.N]))
                x = ex.on_graph(y)
                # The prefix coordinates removed in this test are exactly
                # the old v and column directions.
                residual = tuple(
                    0 if (i < s or ex.N <= i < ex.N + 2 * s) else v for i, v in enumerate(y)
                )
                err = sub(residual, ex.project(s, residual))
                check(dot(err, err) <= ex.eta**2, "bundle replay mark")
                val, cut = ex.oracle(x, s + 1)
                kinds[cut.kind] += 1
                entries.append((x, val, cut))
                if normalized and cut.kind == "normalized wall":
                    # Stationarity and multipliers are checked independently
                    # by projection(). Test the surviving one-sided limits.
                    h, g, q = ex.projection(y, s, ex.rho)
                    for i in range(s, ex.N):
                        left = (i // ex.L) * ex.L
                        check(
                            sign1(sum(h[left : i + 1]) - ex.cap(i), sum(g[left : i + 1]), q) <= 0,
                            "new upper strip",
                        )
                    sv = (2 * val[0] / ex.sigma, 2 * val[1] / ex.sigma, val[2])
                    if cmp(sv, (ex.a, 0, 0)) < 0:
                        sv = (ex.a, 0, 0)
                    check(
                        cmp((0, 1, 1 / q), (ex.C * sv[0] / 3, ex.C * sv[1] / 3, sv[2])) >= 0,
                        "normalized bundle multiplier",
                    )
            if normalized and s:
                y = add(add(y0, mul(a, Y)), mul(2 * a, ex.e[0]))
                y = add(y, mul(a / 2, ex.e[ex.N]))
                x = ex.on_graph(y)
                val, cut = ex.oracle(x, s + 1)
                kinds[cut.kind] += 1
                entries.append((x, val, cut))
            x = ex.on_graph(add(y0, mul(a, Y)))
            x = x[:-1] + (x[-1] + 2 * ex.sigma,)
            val, cut = ex.oracle(x, s + 1)
            kinds[cut.kind] += 1
            entries.append((x, val, cut))
    opt = ex.on_graph(tuple(ex.height(i) if i < ex.N else 0 for i in range(ex.n)))
    check(
        dot(opt, opt) < F(1, 4) and cmp(ex.oracle(opt, ex.N, True)[0], (0, 0, 0)) == 0,
        "bundle optimum",
    )
    entries.append((opt, (0, 0, 0), Cut("minimum", ex.zero)))
    check(
        larger > 0
        and all(
            kinds[k]
            for k in (
                "zero norm",
                "marked norm",
                "radial",
                "graph",
                "normalized wall" if normalized else "geometric wall",
            )
        ),
        ("trigger coverage", kinds, larger),
    )
    if normalized:
        check(kinds["reverse marked norm"] > 0, "upper affine active with nonzero norm")
    return audit_surd(entries, lambda x: ex.oracle(x, ex.N, True)), larger, dict(kinds)


class NestedMarks(BundleExample):
    """Use 3 additions per block, 2 blocks per group, with nonzero raw
    components left after each previous measurement. No square roots are
    needed to normalize the orthogonal directions in this instance.
    """

    def __init__(self, normalized):
        super().__init__(normalized)
        self.N, self.L, self.J = 16, 8, 2
        self.n = self.N + 4 * 9
        self.a = F(1, 16)
        self.offsets = [self.height(i) * (i % self.L) * self.gamma for i in range(self.N)]
        if normalized:
            gp = 2 * self.tau**2 / self.B
            self.offsets = [
                self.a * (32 * self.alpha * (i + 1) + 16 * gp * self.C * (i // self.L))
                for i in range(self.N)
            ]
        rng = Random(232488)
        self.A = [tuple(F(rng.randint(-3, 3), 256) for _ in range(self.n)) for _ in range(self.r)]
        check(sum(dot(row, row) for row in self.A) < F(1, 4), "nested graph")
        self.zero = (0,) * (self.n + self.r)
        self.e = [tuple(int(i == j) for j in range(self.n)) for i in range(self.n)]
        self.cols, self.marks, self.raw = [], [], []
        c, s = F(3, 5), F(4, 5)
        base = self.N
        # Each raw direction leaves a factor 4/5 after a new column is used.
        for _ in range(4):
            original = self.e[base : base + 3]
            base += 3
            self.raw.append(original)
            basis = []
            for j in range(4):
                if j:
                    basis.append(original[j - 1])
                self.marks.append(list(basis))
                M = []
                changed = []
                for v in basis:
                    ext = self.e[base]
                    base += 1
                    m = mul(8 * self.B / c, add(mul(c, v), mul(s, ext)))
                    check(dot(m, v) == 8 * self.B, "nested calibration")
                    residual = sub(v, mul(dot(v, m) / dot(m, m), m))
                    w = sub(mul(s, v), mul(c, ext))
                    check(mul(s, w) == residual and dot(w, w) == 1, "enlarged prefix update")
                    changed.append(w)
                    M.append(m)
                M += [self.zero[: self.n]] * (self.k - j)
                check(sum(dot(m, m) for m in M) < 4, "nested column operator")
                self.cols.append(M)
                basis = changed
        check(base == self.n, "nested dimension")
        for i, row in enumerate(self.cols):
            for w in self.marks[i]:
                check(
                    all(dot(m, w) == 0 for prior in self.cols[:i] for m in prior),
                    "prefix orthogonality",
                )


def nested_mark_test(normalized):
    ex = NestedMarks(normalized)
    entries = []
    changes = 0
    distinct = set()
    for b in range(4):
        raw = ex.raw[b]
        opening = 4 * b
        basis = []
        first = ex.zero[: ex.n]
        x0 = ex.on_graph(first)
        entries.append((x0, *ex.oracle(x0, opening + 1)))
        # Raw columns are recorded before adding the norm at their stage.
        seen = []
        for j in range(1, 4):
            s = opening + j
            prefix = tuple(ex.height(i) if i < s else F(0) for i in range(ex.n))
            y = add(prefix, mul(ex.a, raw[j - 1]))
            seen.append(y)
            for step, y0 in enumerate((y, mul(F(7, 6), y), mul(F(2, 3), add(y, seen[0])))):
                x = ex.on_graph(y0)
                scale = ex.a if normalized else F(1)
                p = mul(1 / scale, y0)
                for v in basis:
                    p = sub(p, mul(dot(p, v) / dot(v, v), v))
                above = dot(p, p) > (ex.alpha if normalized else ex.eta) ** 2
                check(above == (step == 0), "block reset or reuse")
                if above:
                    basis.append(p)
                    changes += 1
                check(len(basis) == j, "selected stage within block")
                residual = y0
                for i in range(s):
                    residual = sub(residual, mul(residual[i], ex.e[i]))
                    for m in ex.cols[i]:
                        if dot(m, m):
                            residual = sub(residual, mul(dot(residual, m) / dot(m, m), m))
                check(ex.project(s, residual) == residual, "raw projected column no longer covered")
                for past in range(opening, s):
                    # A second projection to a later enlarged prefix removes
                    # the first one, and reuses exactly the raw column span.
                    if not ex.marks[past]:
                        continue
                    for idx, v in enumerate(ex.marks[past]):
                        work = v
                        for h in range(past, s):
                            m = ex.cols[h][idx]
                            work = sub(work, mul(dot(work, m) / dot(m, m), m))
                        check(
                            work == mul(F(4, 5) ** (s - past), ex.marks[s][idx]),
                            "projected history",
                        )
                value, cut = ex.oracle(x, s + 1)
                distinct.add(cut.kind)
                entries.append((x, value, cut))
                # At a graph point every row has residual zero. Replay with only row 0.
                v1, g1 = ex.oracle(x, s + 1, known=(0,))
                check(
                    cmp(value, v1) == 0 and (cut.a, cut.q, cut.u) == (g1.a, g1.q, g1.u),
                    "nested replay",
                )
    opt = ex.on_graph(tuple(ex.height(i) if i < ex.N else 0 for i in range(ex.n)))
    check(dot(opt, opt) < F(1, 4), "nested minimizer norm")
    entries.append((opt, (0, 0, 0), Cut("minimum", ex.zero)))
    check(changes == 12 and "marked norm" in distinct, "not enough nested tests")
    return audit_surd(entries, lambda x: ex.oracle(x, ex.N, True)), changes


class NormFrames(BundleExample):
    setup_frames = RepeatedFrames.setup_frames
    rotate = RepeatedFrames.rotate
    world = RepeatedFrames.world
    local = RepeatedFrames.local
    transformed = RepeatedFrames.transformed
    entire = RepeatedFrames.entire

    def __init__(self):
        super().__init__()
        self.setup_frames()


def schedule_test():
    # Scores live on an integer grid in units larger than four
    # neighborhood radii. Fresh rows at a tie must match exactly.
    # The second query depends on the exact first reply.
    from collections import Counter

    grid = 6
    n = 5
    schedules = Counter()
    tests = 0
    pairs = 0
    for shifts in product(range(grid), repeat=n):
        z = (12,) * n
        known = set()
        plan = []
        rows = []
        for t in range(2):
            scores = [v - 6 - u for v, u in zip(z, shifts)]
            best = max(scores)
            fresh = tuple(j for j, sc in enumerate(scores) if sc == best and j not in known)
            plan.append(fresh)
            known.update(fresh)
            winner = min(j for j in known if scores[j] == max(scores[l] for l in known))
            check(scores[winner] == best and winner == scores.index(best), "adaptive schedule")
            for axis in range(n):
                for direction in (-1, 1):
                    v = [8 * sc + (direction if j == axis else 0) for j, sc in enumerate(scores)]
                    check(max(v) == max(v[j] for j in known), "neighborhood replay")
                    tests += 1
            rows.append((z, best, winner))
            z = tuple(12 + (j * (1 + winner) + best) % grid for j in range(n))
        # F(z)=max(0,max_j (|z_j|-6-U_j)). Axis slopes have norm one.
        # Scaling both coordinates and costs by 1/128 places the test in the ball.
        rows.append(((0,) * n, 0, None))
        for z, h, w in rows:
            check(h == max(0, max(abs(a) - 6 - u for a, u in zip(z, shifts))), "graph toy value")
            check(sum(x * x for x in z) <= 128**2, "graph toy norm")
            for y, f, _ in rows:
                check(f >= h + (y[w] - z[w] if w is not None else 0), "graph toy cut")
                pairs += 1
        schedules[tuple(plan)] += 1
    max_extra = 0
    for plan, num in schedules.items():
        extra = sum(max(len(new) - 1, 0) for new in plan)
        max_extra = max(max_extra, extra)
        check(num <= grid ** (n - extra), "independent shift charge per schedule")
    check(max_extra == n - 1, "many-way tie")
    return len(schedules), tests, pairs


def mixed_shift_test():
    """Finite first-appearance schedules for graph rows and affine pairs.

    Integer coordinates, in units of 2^-28. One score unit is 2^-28 / 256
    in F. The small centers are grid multiples of 2^-20. The local probe
    displacement is one coordinate unit. The graph rows are +/- (1/4,0).
    """
    from collections import Counter

    grid = 4
    unit = 1 << 28
    step = 256
    # sigma=1/8, d=1/2, a=1/16, v=e1, r=0,+/-e2.
    slopes = [(0, 0, 0, 0)]
    slopes.extend(((-32, 0, 128, 0), (32, 0, -128, 0), (32, 0, 0, 128), (-32, 0, 0, -128)))
    slopes.extend([(-1, b, 0, 0) for b in (0, 1, -1)])
    obj = (-1, 0, 0, 1, 1, 2, 3, 4)
    optimum = (unit // 8, 0, unit // 32, -unit // 32)
    edges = tuple((j, a) for j in range(4) for a in (-1, 1))
    schedules = Counter()
    pairs = probes = both = split = 0
    max_tie = 0
    for shift in product(range(grid), repeat=5):
        b = [0] + [-128 * step * shift[i] + (unit // 16 if i >= 2 else 0) for i in obj[1:]]
        h0 = unit // 2048
        known = set()
        schedule = []
        entries = []
        center = (0, 0, h0, h0)
        for t in range(4):
            values = [dot(a, center) + c for a, c in zip(slopes, b)]
            high = max(values)
            winner = values.index(high)
            # The 4u threshold prior to division by two is 512 score units.
            close = {obj[j] for j in range(1, len(obj)) if high - values[j] <= 512}
            new = tuple(sorted(close - known))
            schedule.append(new)
            known.update(close)
            max_tie = max(max_tie, len(new))
            both += bool(close & {0, 1} and close & {2, 3, 4})
            seen = [0] + [j for j in range(1, len(obj)) if obj[j] in known]
            winners = set()
            for dim, direction in ((0, 0),) + edges:
                p = tuple(x + direction * int(l == dim) for l, x in enumerate(center))
                check(dot(p, p) < unit**2 // 4, "mixed radial")
                v = [s + direction * a[dim] for s, a in zip(values, slopes)]
                direct = max(v)
                j = v.index(direct)
                replay = max(seen, key=lambda l: v[l])
                check(j == replay and v[replay] == direct, "mixed neighborhood replay")
                # Formula independent of the table of slopes.
                y, w, z, q = p
                graph = [32 * abs(4 * z - y), 32 * abs(4 * q + y)]
                affine = [unit // 16 - y + s * w for s in (0, 1, -1)]
                check(
                    direct
                    == max(
                        [0] + [val - 128 * step * shift[k] for k, val in enumerate(graph + affine)]
                    ),
                    "mixed direct",
                )
                winners.add(obj[j])
                entries.append((p, direct, j))
                probes += 1
            split += len(winners) > 1
            if t == 0:
                # The second center depends on the exact label and value.
                m = (winner + high // (128 * step)) % grid
                center = (
                    0,
                    (1 - 2 * (winner % 2)) * step * 128 * (m + 1),
                    h0 - step * 4,
                    h0 - step * 5,
                )
            elif t == 1:
                center = (
                    0,
                    (-1 if winner < 6 else 1) * step * 128 * 4,
                    h0 + step * 5,
                    h0 + step * 4,
                )
            else:
                center = (0, 0, h0, h0)
        schedules[tuple(schedule)] += 1
        check(
            dot(optimum, optimum) < unit**2 // 4
            and max(dot(a, optimum) + c for a, c in zip(slopes, b)) == 0,
            "mixed optimum",
        )
        entries.append((optimum, 0, 0))
        for x, h, l in entries:
            check(dot(slopes[l], slopes[l]) <= 256**2, "mixed norm")
            check(dot(slopes[l], x) + b[l] == h, "mixed exact support")
            for y, f, _ in entries:
                check(dot(slopes[l], y) + b[l] <= f, "mixed all pairs")
                pairs += 1
    for plan, number in schedules.items():
        extras = sum(max(0, len(z) - 1) for z in plan)
        check(number <= grid ** (5 - extras), "joint conditional charge")
    check(max_tie == 5 and both > 0 and split > 0 and len(schedules) > 5, "mixed tie coverage")
    return pairs, (len(schedules), probes, both, split)


def posterior_pad_test():
    # A toy uniform index protected by an independent row. Every initial
    # conditional atom is equal; conditioning on the row recovers the index.
    for b in (1, 3, 7):
        n = 2**b
        for msg in range(n):
            joint = [(key, key ^ msg) for key in range(n)]
            check(sorted(i for _, i in joint) == list(range(n)), "conditional uniformity")
            check(all((msg ^ key) == i for key, i in joint), "posterior recovery")


class NormalizedExample(GroupedExample):
    """Grouped one-sided prefix constraints and two-sided affine scores."""

    def __init__(self):
        super().__init__()
        self.one_sided = True
        self.B = F(1, 200)
        self.C = 100 * self.J * self.B
        self.alpha = F(1, 10**7)
        self.tau = F(1, 5000)
        self.rho = self.C * self.a
        self.delta = 8 * self.alpha / self.C
        self.offsets = [
            self.a * (16 * self.alpha * (j + 1) + 10 * self.tau * self.C * (j // self.L))
            for j in range(self.N)
        ]
        check(self.offsets[-1] < self.a / 4 and self.L * self.delta < self.B, "normalized scales")

    def wall_cut(self, y, j, t):
        u, v, q = self.projection(y, j, self.rho)
        norm2 = dot(u, u) + q * dot(v, v)
        return Cut(
            "normalized wall",
            mul(t / self.C, u) + (0,) * self.r,
            -t * (self.a + self.rho * norm2 / (2 * self.C)),
            mul(t / self.C, v) + (0,) * self.r,
            q,
        )

    def certify(self, x, j, val, cut):
        if dot(x, x) > 1:
            check(cut.kind in ("radial", "graph"), "outside protection")
            return
        s = (val[0] * 2 / self.sigma, val[1] * 2 / self.sigma, val[2])
        if cmp(s, (self.a, 0, 0)) < 0:
            s = (self.a, 0, 0)
        y = x[: self.n]
        w2 = dot(y[j - 1 :], y[j - 1 :])
        end = ((j - 1) // self.L + 1) * self.L
        for i in range(j - 1, end):
            if self.L == 1:
                # Here residual correlation is allowed even on the first facet.
                a, b, q = s
                check(
                    sign2(2 * self.alpha * a - abs(y[i]), 2 * self.alpha * b, q, self.tau / 2, w2)
                    >= 0,
                    "fixed residual witness",
                )
            else:
                check(cmp(s, (abs(y[i]) / (2 * self.alpha), 0, 0)) >= 0, "normalized witness")
        for i in range(end, self.N):
            check(y[i] ** 2 <= self.tau**2 * w2 / (4 if self.L == 1 else 1), "later scalar")
            check(sum(y[i // self.L * self.L : i + 1]) ** 2 <= self.B**2 * w2, "later partial sum")
        check(cmp(val, (self.sigma * self.a / 4, 0, 0)) > 0, "gap at query")
        if cut.kind == "normalized wall":
            u, v, q = self.projection(y, j - 1, self.rho)
            # q=1/lambda^2 by construction even in the interior.
            check(
                q > 0 and cmp((0, 1, 1 / q), (self.C * s[0] / 3, self.C * s[1] / 3, s[2])) >= 0,
                "visible value and norm multiplier",
            )
            for i in range(j - 1, self.N):
                start = i // self.L * self.L
                check(
                    sign1(sum(u[start : i + 1]) - self.cap(i), sum(v[start : i + 1]), q) <= 0,
                    "winning dual loses a later strip",
                )
        return s


class NormalizedFixed(NormalizedExample):
    """Individual-constraint variant with B=tau and offset 16*j*tau*a.

    These fixed data have slack to omit the alpha terms in the cap and
    offset. The general coarse-accuracy proof includes those terms.
    """

    def __init__(self):
        super().__init__()
        self.L = 1
        self.J = self.N
        self.alpha = F(1, 10**8)
        self.tau = F(1, 50000)
        self.B = self.tau
        self.C = F(1)
        self.rho = self.a
        self.delta = F(0)
        self.offsets = [self.a * 16 * (j + 1) * self.tau for j in range(self.N)]
        check(self.N * self.tau <= F(1, 1000) and 6 * self.alpha < self.tau / 2, "single strips")


def normalized_tests(fixed=False):
    from collections import Counter

    ex = NormalizedFixed() if fixed else NormalizedExample()
    entries, kinds = [], Counter()
    rng = Random(180531)
    scales = set()

    def add_record(x, j):
        value, cut = ex.oracle(x, j)
        s = ex.certify(x, j, value, cut)
        if s:
            scales.add(cmp(s, (2 * ex.a, 0, 0)))
        kinds[cut.kind] += 1
        entries.append((x, value, cut))

    for j in range(1, ex.N + 1):
        for t, w in enumerate(
            (F(0), ex.rho, 2 * ex.rho, 3 * ex.rho, F(12, 25), F(1, 3), F(1, 12), F(1, 4), F(2, 5))
        ):
            y = [F(0)] * ex.n
            y[-1] = w
            for i in range(ex.N):
                if i < j - 1:
                    y[i] = ex.a if t != 5 else rng.choice((-1, 1)) * ex.a
                elif i // ex.L == (j - 1) // ex.L:
                    y[i] = rng.choice((-1, 1)) * (
                        2 * ex.alpha * ex.a + (ex.tau * w / 2 if fixed else 0)
                    )
                else:
                    y[i] = rng.choice((-1, 1)) * ex.tau * w / (2 if fixed else 1)
            if j > 1 and t == 6:
                y[0] = F(1, 3)
            if j > 1 and t == 7:
                y[0] = -F(1, 4)
            x = ex.on_graph(y)
            add_record(x, j)
            if t == 4:
                # At a large graph score these violate the bound at scale a.
                y[j - 1] = 4 * ex.alpha * ex.a
                x = ex.on_graph(y)
                for t2 in (2 * ex.a, F(1), F(10**10)):
                    add_record(x[:-1] + (x[-1] + t2 * ex.sigma,), j)
        add_record(ex.zero, j)
        add_record((F(10**20),) + (0,) * (len(ex.zero) - 1), j)
    ystar = (ex.a,) * ex.N + (0,) * (ex.n - ex.N)
    xstar = ex.on_graph(ystar)
    check(dot(xstar, xstar) <= F(1, 4), "normalized minimum")
    entries.append((xstar, (0, 0, 0), Cut("min", ex.zero)))
    check(
        all(kinds[k] for k in ("facet", "reverse", "radial", "graph", "normalized wall")),
        "missing branch",
    )
    # Use a point on the comparison threshold with the graph term winning.
    x = ex.zero[:-1] + (2 * ex.a * ex.sigma,)
    add_record(x, 1)
    check(scales == {-1, 0, 1}, "missing visible scales")
    total = audit_surd(entries, lambda x: ex.oracle(x, ex.N, True))
    return total, dict(kinds)


def test_simulation():
    # One and the same convex graph objective for all six paths of each
    # matrix. The constant branch can hide a nominated maximizing row.
    rows_list = ((1, -1), (-1, 1), (1, 1))
    amp = F(1, 16)
    r = 5
    count = pairs = public = graph = 0
    origin = (0,) * (r + 2)
    floor = F(1, 16)
    for A in product(rows_list, repeat=r):
        slopes = [
            mul(-amp / 2, row) + tuple(F(i == j, 2) for j in range(r)) for i, row in enumerate(A)
        ]
        planes = [(origin, floor / 2)] + [(mul(s, g), F(0)) for g in slopes for s in (1, -1)]
        entries = []

        def play(state, label, picked=None, A=A, slopes=slopes):
            trajectory = []
            for t in range(3):
                y = (F((state + label + 2 * t) % 5, 12), F((state * state + t + 1) % 7, 15))
                z = tuple(F((j + state + t + label) % 6 - 2, 40) for j in range(r))
                js = range(r) if picked is None else [picked[t]]
                vals = [(abs(z[j] - amp * dot(A[j], y)), -j) for j in js]
                val, neg = max(vals)
                j = -neg
                sig = 1 if z[j] - amp * dot(A[j], y) >= 0 else -1
                reward = max(val, floor) / 2
                slope = mul(sig, slopes[j]) if val > floor else origin
                trajectory.append((j, (y + z, reward, slope)))
                score = reward.numerator + reward.denominator
                state = (score + (j + sig if val > floor else label) + state * 5 + 2 * t) % 13
            return trajectory

        for initial in (0, 1, 8):
            samples = [play(initial, label) for label in (0, 1)]
            for label, actual in enumerate(samples):
                ids = [step[0] for step in actual]
                check(actual == play(initial, label, ids), "guessed index simulation")
                for _, step in actual:
                    check(step == affine_reply(planes, step[0]), "replayed tie rule")
                    entries.append(step)
                    if step[2] == origin:
                        public += 1
                    else:
                        graph += 1
                count += 1
        pairs += audit(entries, (origin, floor / 2))
    check(public and graph, "both replay branches")
    return count, pairs


def coded_rows_test():
    # At an arbitrarily selected row fraction, a common fixed summary
    # can serve many alternative labels if the runs are long enough.
    # Row queries are made at y=0, with just one positive z coordinate.
    from itertools import combinations

    rng = Random(2549)
    tests = 0
    for p, t in ((4, 1), (6, 2), (8, 2)):
        idx = range(p)
        groups = list(combinations(idx, t))
        r = len(groups)
        origin = (0,) * (r + p)
        samples = [tuple(rng.randrange(256) for _ in idx) for g in groups]
        A = [tuple(F(v - 128, 4096) for v in a) for a in samples]
        check(sum(dot(a, a) for a in A) < F(1, 4), "matrix bound")
        table = {}
        for block in combinations(idx, t + 1):
            val = 0
            for j in block:
                val ^= samples[groups.index(tuple(i for i in block if i != j))][j]
            table[block] = val
        check(len(table) * (t + 1) == r * (p - t), "message length")
        entries = []
        slopes = [mul(F(-1, 2), a) + tuple(F(i == j, 2) for j in range(r)) for i, a in enumerate(A)]
        planes = [(mul(s, g), 0) for g in slopes for s in (1, -1)]
        for i in idx:
            seen = {}
            for j, g in enumerate(groups):
                if i not in g:
                    continue
                x = (0,) * p + tuple(F(j == l, 4) for l in range(r))
                row = affine_reply(planes, x)
                check(row[1] == F(1, 8) and row[2] == slopes[j], "row query")
                entries.append(row)
                seen[g] = tuple(128 - 8192 * v for v in row[2][:p])
                check(seen[g] == samples[j], "read back the slope")
            check(len(seen) * p == t * r, "row budget")
            col = []
            for g in groups:
                if i in g:
                    val = seen[g][i]
                else:
                    block = tuple(sorted(g + (i,)))
                    val = table[block]
                    for h in g:
                        w = seen[tuple(q for q in block if q != h)][h]
                        check(w.denominator == 1, "integer packet")
                        val ^= w.numerator
                col.append(F(val - 128, 4096))
            check(tuple(col) == tuple(a[i] for a in A), "target column oracle")
            q = tuple(F(i == j, 4) for j in idx) + mul(F(1, 4), col)
            row = affine_reply(planes, q)
            check(row[1] == 0 and dot(q, q) < 1, "basis point on graph")
            entries.append(row)
        tests += audit(entries, (origin, 0))
    return tests


def test_old_patches():
    # A low-rank tangent from an old epoch can reveal its hidden orientation
    # to a later query through an arbitrarily small transverse difference.
    # Two projections share one exact direction, but have different actions
    # off that line. Both completed maxima are genuine convex functions.
    z = (0, 0, 0)
    a = (F(1, 2), 0, 0)
    b = (0, 1, 0)
    result = 0
    for v in ((0, 1, 0), (0, F(3, 5), F(4, 5))):

        def proj(x, v=v):
            return add((x[0], 0, 0), mul(dot(v, x), v))

        def oracle(x, proj=proj):
            u = proj(x)
            old = F(dot(u, u), 2)
            new = F(dot(x, x), 2) - F(1, 10000)
            return (x, old, u) if old >= new else (x, new, x)

        entries = [oracle(a)]
        for j in (20, 80, 200):
            d = F(1, 2**j)
            entries.append(oracle(add(a, mul(d, b))))
            check(mul(1 / d, sub(entries[-1][2], entries[0][2])) == proj(b), "orientation leakage")
        # Supports are checked with a unit slope bound and an affine extension.
        result += audit(entries, (z, 0), lambda x: oracle(x)[1])
    return result


def determinant(M):
    M = [list(row) for row in M]
    d = F(1)
    for i in range(len(M)):
        piv = next((j for j in range(i, len(M)) if M[j][i]), None)
        if piv is None:
            return F(0)
        if piv != i:
            M[i], M[piv] = M[piv], M[i]
            d = -d
        a = M[i][i]
        d *= a
        for j in range(i + 1, len(M)):
            M[j] = list(sub(M[j], mul(F(M[j][i], a), M[i])))
    return d


def gram_volume_tests():
    rng = Random(5261)

    def gram(X):
        return determinant([[dot(u, v) for u in X] for v in X])

    trials = 0
    for t in (2, 17, 50):
        for k in range(1, 7):
            n = 2 * k + 3
            Y = []
            for i in range(k):
                y = tuple(F(rng.randint(-3, 3), 11) for _ in range(n))
                if i:
                    y = add(Y[-1], mul(F(1, 2**t), y))
                Y.append(y)
            for h in (0, 1, k):
                Z = [(0,) * h + v[h:] for v in Y]
                B = []
                vol2 = F(1)
                for v in Z:
                    r = v
                    for p in B:
                        r = sub(r, mul(F(dot(p, r), dot(p, p)), p))
                    if not dot(r, r):
                        vol2 = 0
                        break
                    B.append(r)
                    vol2 *= dot(r, r)
                check(gram(Y) >= gram(Z) == vol2, "projection or Gram volume")
                trials += 1
    return trials


def power_two_test():
    # Scalar dyadic stress tests, including grouped walls and shorter
    # translated frames with their own label costs and lag parameters.
    from math import factorial

    def pow2(e):
        return F(1 << e) if e >= 0 else F(1, 1 << (-e))

    def log_floor(x):
        return x.bit_length() - 1

    def ceil_sqrt_pow2(x):
        return 1 << (((x - 1).bit_length() + 1) // 2)

    profiles = 0
    for ell in (1024, 4096, 16384):
        D, n = 1 << ell, 1 << (ell - 1)
        r = n
        T0 = r // 4
        R = ell * ell // 100
        H0 = ell
        check(7 + ell // 2 <= R and 10 + 7 * R < ell * ell // 2, "graph scale and gap")
        check(H0 ** (H0 - 1) < (4**H0) * factorial(H0 - 1), "sum of lag costs")
        ell2 = log_floor(ell)
        for mode in ("fixed", "linear", "medium", "cap", "large"):
            m = {
                "fixed": 3 * D * ell**2,
                "linear": 3 * D * ell**2,
                "medium": D << (ell // 4),
                "cap": D << (7 * ell // 10),
                "large": D * D // (1 << 16),
            }[mode]
            k = 1000 + (1000 * m + D * R - 1) // (D * R)
            check(m <= D * k * R // 1000, "message charge")
            if mode == "fixed":
                H = L = C = 1
                tau = 100 * ceil_sqrt_pow2(2 * (ell + k)) * pow2(-ell // 2)
                B = tau
                delta = 0
            else:
                H = ell if k * ell**2 <= D else 1
                h = max(
                    ((k - 1).bit_length() + 3) // 4, (ell + 2 * log_floor(k) - 2 * ell2) // 14 - 3
                )
                L = 1 << (4 * h)
                tau = 100 * ceil_sqrt_pow2(2 * ell) * pow2(-ell // 2)
                C = (1 << h) * ceil_sqrt_pow2(H)
                B = tau * (1 << (2 * h))
                delta = 2 * pow2(-5 * ell)
                check(k <= L and (k - 1) * (L // k) < L, "group block capacity")
                lam = F(n * B, 10 * L)
                check(1 + 3 * ell + 4 * L * lam**2 / n < lam * B and lam * tau < 1, "moments")
            beta = C * tau / H
            J = min(int(R // (100 * beta)), n // (512 * L))
            N = J * L
            check(0 < beta < F(1, 1000) and J > 0 and 48 * J * beta <= F(R, 2), "geometric weights")
            check(
                N <= n // 512 and H * L < n // 10 and 3 * B / 2 + L * delta <= 2 * C * beta,
                "local caps",
            )
            # 40 is a sample list constant for the numerical profile.
            label = k * n if mode == "fixed" else 40 * N * L * ell
            guesses = m + label + 6 * D * ell + 10 * k * ell
            check(guesses < D * k * R // 8, "labels, stages, positions and shift schedule")
            check(
                guesses < k * R * (r - r // 2) and guesses < 8 * k * R * (r // 2 - T0),
                "both shift cases",
            )
            check(
                16 * k * R - 6 * R - 7 >= 8 * k * R and 4 * ell + 100 < R, "jitter and graph errors"
            )
            check(
                C * tau < 1
                and L * pow2(-2 * ell) < beta / 4
                and 10 * C * pow2(-5 * ell) < pow2(-2 * ell),
                "affine margins",
            )
            profiles += 1
            # The same block length with shorter frames.  Work with
            # binary exponents only, even for precision exp(-D).
            R0 = 5000 * ell
            for Rt in (R0, max(R0, ell * ell // 150), max(R0, (1 << (ell // 3)) // 70), D // 70):
                E = Rt // R0
                Je = min(int(R0 // (100 * beta)), n // (512 * L))
                Ne = L * Je
                local_m = 3 * D * Rt if mode in ("fixed", "linear") else (m * Rt) // R
                # Reuse the dyadic profile, allowing spare memory bits.
                check(local_m <= D * k * Rt // 1000, "precision-scaled memory")
                labels = k * n if mode == "fixed" else 40 * E * Ne * L * ell
                guesses = local_m + labels + 10 * D * ell + 10 * k * ell
                check(2 * E * R0 >= Rt and E >= 1 and Ne > 0, "frame count")
                check(guesses < D * k * Rt // 8, "short-frame label budget")
                check(guesses < k * Rt * (r - r // 2), "short-frame unused rows")
                check(16 * k * Rt - 16 * Rt - 7 >= 8 * k * Rt, "local shift list")
                check(ell + 96 * beta * Je + 8 < 2 * R0, "last local weight")
                check(12 * Rt - 4 * (E - 1) * R0 >= 8 * Rt, "translated tolerance")
                check(16 * Rt + 8 * (E - 1) * R0 + R0 + 3 < 100 * Rt, "translated output gap")
                if mode in ("cap", "large"):
                    check(Je == n // (512 * L), "short-frame dimension cap")
                profiles += 1
        for mode in ("coarse", "plateau", "middle", "large"):
            m = {
                "coarse": D * ell,
                "plateau": 3 * D * ell**2,
                "middle": D << (ell // 2),
                "large": D << (4 * ell // 5),
            }[mode]
            k = max(ell, (m + D - 1) // D)
            # Z=2^zbits. Use a dyadic truncation of M0 and a small
            # constant in the resulting number of stages.
            zbits = (
                ell // 4 if mode == "coarse" else (15 * ell // 14 if mode == "plateau" else 2 * ell)
            )
            Mexp = min((5 * (ell - ell2) + 3 * log_floor(k)) // 7, ell - ell2, 2 * zbits // 3)
            Lexp = max(
                (k - 1).bit_length(), (2 * Mexp + 4) // 5, (2 * (2 * Mexp + ell2 - ell) + 2) // 3
            )
            Lexp += Lexp % 2
            Nexp = Mexp - 48 - (Mexp % 2)
            N = 1 << Nexp
            L = 1 << Lexp
            J = N // L
            check(J * L == N and J > 0 and L >= k and (k - 1) * (L // k) < L, "polynomial block")
            a = pow2(-2 - Nexp // 2)
            alpha = F(1, 10**6 * N)
            sigma = F(alpha * pow2(-ell // 2), 10**6)
            tau = 100 * ceil_sqrt_pow2(2 * ell) * pow2(-ell // 2)
            B = tau * (1 << (Lexp // 2))
            C = 1 + 100 * J * B
            delta = 8 * alpha / C
            check(
                a * a * 16 * N == 1
                and 2 * (B + L * delta) * ceil_sqrt_pow2(J) <= 1
                and 100 * J * (B + L * delta) <= C,
                "multiplier",
            )
            check(
                C * tau * J < F(1, 1000) and C * tau * 10 * J + 16 * alpha * N < F(1, 4),
                "last offset",
            )
            check(
                2**10 * 120 * pow2(ell // 2) * sigma <= alpha and pow2(-5 * ell) < a * alpha / 2,
                "scaled graph",
            )
            guesses = m + 40 * N * L * ell + T0 * (2 * ell + 1) + 10 * k * ell
            check(guesses < 10 * k * (r - T0), "normalized guess cost")
            check(sigma * a / 4 > 4 * pow2(-ell // 2 - zbits), "polynomial gap")
            profiles += 1
    return profiles


def marked_norm_profiles():
    """Dyadic budgets for the marked-norm variants with enlarged prefixes."""
    profiles = 0
    for ell in (1024, 4096, 16384):
        n = 1 << (ell - 1)
        D = n * 2
        R = ell * ell // 100
        logell = ell.bit_length() - 1
        T0 = n // 4
        tau = F(200 * (1 << ((logell + 1) // 2)), 1 << (ell // 2))
        for e in (20, ell // 12, ell // 5):
            k = 1 << e
            m = (k // 1000 - 1) * D * R
            p = 1 << max(0, (ell // 5 - e) // 2 - 5)
            for quant in (1, p):
                H = ell
                Lexp = ell // 4 - (logell + 1) // 2 - 10 - (quant.bit_length() - 1)
                L = 1 << (Lexp - Lexp % 2)
                B = tau * (1 << ((L.bit_length() - 1) // 2))
                Ch = 1 << ((logell + 1) // 2)
                C = Ch * (1 << ((L.bit_length() - 1) // 2))
                beta = 4 * tau / Ch
                J = int(R // (100 * beta))
                N = J * L
                check(
                    quant * k <= L and L % k == 0 and N * (quant * k + 1) < n // 512,
                    "enlarged prefix",
                )
                check(quant * quant * k * L * H * 1024 < n, "joint matrix blocks")
                check(
                    8 * B < F(1, 100) and C * beta == 4 * B and B * B == L * tau * tau,
                    "angular scales",
                )
                check(J > 0 and beta < F(1, 1000) and 48 * beta * J <= F(R, 2), "angle weights")
                check(C * (B + 2 * tau * tau / B) < F(1, 10), "norm slope")
                check(6 * tau * tau * C / B <= 2 * H * beta, "angle lag comparison")
                label = 10**8 * (quant**2) * k * L * ell * N
                check(m + label + 10 * D * ell < D * k * R // 8, "joint norm labels")
                check((L // k) * (k - 1) + 1 <= L, "center plus raw columns")
                profiles += 1
            Lexp = ell // 4 - (logell + 3) // 4
            L = 1 << (Lexp - Lexp % 2)
            Jexp = ell // 2 - (logell + 1) // 2 - 48
            J = 1 << (Jexp - Jexp % 2)
            N = J * L
            check(k <= L and N * (k + 1) < n // 512, "coarse enlarged prefix")
            B = tau * (1 << ((L.bit_length() - 1) // 2))
            C = 1 + 100 * J * B
            gp = 2 * tau * tau / B
            alpha = F(1, 10**6 * N)
            delta = 8 * alpha / C
            check(32 * alpha * N + 16 * gp * C * J < F(1, 4), "norm offsets")
            check(C * (B + gp) < F(1, 10) and J * (B + L * delta) <= C / 100, "norm wall")
            check((B + L * delta) ** 2 * J < F(1, 4), "norm multipliers")
            check(
                N * (10**8) * k * L * ell + 2 * D * k < 10 * k * (n - T0),
                "coarse joint label budget",
            )
            a = F(1, 4 * (1 << ((N.bit_length() - 1) // 2)))
            check(
                alpha * a * F(1, 4 * 10**6 * (1 << (ell // 2))) > F(4, 1 << (13 * ell // 8)),
                "coarse norm gap",
            )
            profiles += 1
    return profiles


def block_trigger_test(normalized):
    """Two small blocks per group. Test before replying, including repeats,
    equality at the threshold and a later unused stage. Each group shares
    a basis for raw or normalized columns. Given the fixed scores, the
    second replay uses the stage schedule and row IDs. This tests geometry.
    """
    ex = NormalizedExample() if normalized else GeometricExample(True)
    tol = ex.alpha if normalized else ex.eta
    replies = []
    stages = []
    rank_changes = []
    T0, k = 7, 2
    equality = 0
    kinds = set()
    for group in range(ex.J):
        basis = []
        witnesses = []
        stage = group * ex.L + 1
        for block in range(ex.L // k):
            before = len(witnesses)
            starting = stage
            base = tuple(ex.height(j) if j < starting else F(0) for j in range(ex.n))
            base = base[:-1] + (F(7, 20),)
            for step in range(T0):
                scale = ex.a if normalized else F(1)
                y = base
                if step == 0:
                    y = ex.zero[: ex.n]
                elif step in (3, 4, 5):
                    # A zero base component is orthogonal to the old span.
                    y = list(base)
                    y[starting + 1] = tol * scale * (F(1, 2) if step == 3 else 1)
                    y = tuple(y)
                elif step == 6:
                    y = mul(-1, base)
                x = ex.on_graph(y)
                if step == 5:
                    x = x[:-1] + (x[-1] + 4 * ex.sigma,)
                errs = sub(x, ex.on_graph(y))[ex.n :]
                best = max(map(abs, errs))
                row = next(j for j, r in enumerate(errs) if abs(r) == best)
                elig = dot(x, x) <= 1 and (normalized or best <= 2 * ex.sigma)
                if elig:
                    s = max(ex.a, best / ex.sigma) if normalized else F(1)
                    z = mul(1 / s, y)
                    p = z
                    for q in basis:
                        p = sub(p, mul(dot(p, q) / dot(q, q), q))
                    check(all(dot(p, q) == 0 for q in basis), "greedy projection")
                    if dot(p, p) > tol**2:
                        basis.append(p)
                        witnesses.append(z)
                        stage += 1
                    elif dot(p, p) == tol**2:
                        equality += 1
                check(stage == starting + (step > 0), "incorrect time of change")
                val, cut = ex.oracle(x, stage)
                if normalized:
                    ex.certify(x, stage, val, cut)
                else:
                    check(ex.eligible(x, stage), "geometric test at new stage")
                kinds.add(cut.kind)
                stages.append((stage, row))
                replies.append((x, val, cut))
            rank_changes.append(len(witnesses) - before)
        check(stage == (group + 1) * ex.L - 1, "unused label not exercised")
        G = [[dot(v, w) for w in witnesses] for v in witnesses]
        check(determinant(G) > tol ** (2 * len(witnesses)), "trigger determinant")
    for (x, f, g), (stage, row) in zip(replies, stages):
        y, h = ex.oracle(x, stage, False, (row,))
        check(cmp(f, y) == 0 and (h.a, h.u, h.q) == (g.a, g.u, g.q), "stage and row replay")
    check(equality == 8 and set(rank_changes) == {1}, "blocks and exact threshold")
    opt = ex.on_graph(tuple(ex.height(i) if i < ex.N else 0 for i in range(ex.n)))
    replies.append((opt, (0, 0, 0), Cut("zero", ex.zero)))
    check("facet" in kinds and "graph" in kinds and len(kinds) > 2, "stage coverage")
    return audit_surd(replies, lambda x: ex.oracle(x, ex.N, True)), len(rank_changes), equality


def multi_tape_test():
    """Four tapes share one basis in this finite synchronization test.

    The proof uses a separate span per tape. Here the common basis tests
    dependent pauses, early finishers and cross-tape interpolation.
    """
    ex = GeometricExample(True)
    records = []
    sizes = []
    finished = set()
    for block in range(ex.J):
        start = block * ex.L + 1
        stage = start
        basis = []

        def query(first, tail, amp):
            y = tuple(ex.height(i) if i < first else 0 for i in range(ex.n))
            y = list(y)
            y[tail] = amp
            return ex.on_graph(y)

        empty = ex.zero
        a = query(start, -1, F(1, 3))
        b = query(start, -2, F(1, 4))
        c = query(start + 1, -2, F(1, 4))
        u = query(start + 1, -1, F(1, 3))
        # a repeats across tapes in one collection. The second pair
        # of new columns has one dependency modulo the first pair.
        tapes = [
            [empty, a, a, empty, a, empty, u, u, u, empty],
            [a, empty, a, a, a, empty, a, a, a, a],
            [empty, empty, b, b, b, c, c, c, empty, empty],
            [empty] * 10,
        ]
        time = [0] * len(tapes)
        changes = [[] for _ in tapes]

        def perpendicular(y, basis=basis):
            for q in basis:
                y = sub(y, mul(dot(y, q) / dot(q, q), q))
            return y

        def emit(x, stage):
            check(ex.eligible(x, stage), "tape at current stage")
            value, cut = ex.oracle(x, stage)
            records.append((x, value, cut))

        while True:
            waiting = []
            for t, tape in enumerate(tapes):
                while time[t] < len(tape):
                    x = tape[time[t]]
                    p = perpendicular(x[: ex.n])
                    if dot(p, p) > ex.eta**2:
                        waiting.append((t, x))
                        break
                    emit(x, stage)
                    time[t] += 1
            if not waiting:
                break
            sizes.append(len(waiting))
            for t, x in waiting:
                p = perpendicular(x[: ex.n])
                if dot(p, p) > 0:
                    basis.append(p)
            stage += 1
            for t, x in waiting:
                changes[t].append(time[t] // 5)
                emit(x, stage)
                time[t] += 1
            finished.update(t for t, count in enumerate(time) if count == 10)
        check(stage == start + 2 and len(basis) == 3, "simultaneous dependent growth")
        check(changes == [[0, 1], [0], [0, 1], []], "per-tape block counts")
        check(time == [10] * 4, "tape incomplete")
    check(sizes == [3, 2] * ex.J and {1, 3} <= finished, "collection sizes")
    opt = ex.on_graph(tuple(ex.height(i) if i < ex.N else 0 for i in range(ex.n)))
    records.append((opt, (0, 0, 0), Cut("zero", ex.zero)))
    return audit_surd(records, lambda x: ex.oracle(x, ex.N, True)), sizes


def finite_marking_test():
    """A discrete two-column version of the simultaneous argument.

    Each label reads one nominated row, then tests the corresponding
    column. The graph replay uses z_i=1/2 and then y=e_i/4. A bit can
    depend on the full row, e.g. a one-time pad for unknown rows. Both runs
    start in the SAME state. With both nominated rows guessed, each unseen
    row can pass at most one of the four possible pairs of bits.
    """
    from collections import Counter

    r = 7
    candidates = tuple(product((0, 1), repeat=2))

    def predict(i, state, a):
        # The bit strings have no accidental symmetry requirement, except
        # the one coordinate of the nominated row that the reader knows.
        return tuple(
            a[i] if j == i else ((state >> (j % 2)) ^ a[1 - i] ^ (j * i) ^ (a[i] * (j // 2))) & 1
            for j in range(r)
        )

    def winners(i, A):
        # At x=(0,z), z_i=1/2, the nominated row is the unique winner.
        # At the next call y=e_i/4, x is on the graph of A/8 if z is
        # the corresponding column divided by 32.
        return tuple(a[i] for a in A)

    failures = Counter()
    total, zero, one, two = 0, 0, 0, 0
    for A in product(candidates, repeat=r):
        columns = [winners(i, A) for i in (0, 1)]
        worst = 0
        for state in range(4):
            answers = [predict(i, state, A[i]) for i in (0, 1)]
            rank = sum(a == b for a, b in zip(columns, answers))
            worst = max(worst, rank)
            if rank == 2:
                failures[(state, A[0], A[1])] += 1
                for j in range(2, r):
                    check((answers[0][j], answers[1][j]) == A[j], "unseen row not forced")
        total += 1
        zero += int(worst == 0)
        one += int(worst == 1)
        two += int(worst == 2)
    check(total == 4**r and zero and one and two, "all mark ranks required")
    check(max(failures.values()) == 1, "conditional failure was too frequent")
    check(F(two, total) <= 4 * F(1, 4) ** (r - 2), "simultaneous counting bound")

    # Replay both stages as an exact max-affine graph when both tests pass.
    # Incorporate the global minimizer and every ordered pair in every run.
    pair_checks = 0
    for state, a0, a1 in failures:
        A = (a0, a1) + tuple(
            (predict(0, state, a0)[j], predict(1, state, a1)[j]) for j in range(2, r)
        )
        slopes = []
        origin = (0,) * (2 + r)
        for j, a in enumerate(A):
            g = mul(F(-1, 16), a) + tuple(F(i == j, 2) for i in range(r))
            slopes.extend(((g, 0), (mul(-1, g), 0)))
        entries = []
        for i in (0, 1):
            x = (0, 0) + tuple(F(i == j, 2) for j in range(r))
            xx = tuple(F(i == j, 4) for j in (0, 1)) + mul(F(1, 32), predict(i, state, A[i]))
            entries.extend([affine_reply(slopes, x), affine_reply(slopes, xx)])
            check(entries[-1][1] == 0 and entries[-2][1] == F(1, 4), "row selection")
        pair_checks += audit(
            entries, (origin, 0), lambda y, planes=slopes: max(dot(g, y) for g, _ in planes)
        )
    return (zero, one, two), pair_checks


def crossing_checks():
    # H=1 tests the two lines with eta/a_i = beta^2. Larger H also
    # tests a variant with affine error growing in lag up to saturation.
    # The two comparison lines are increasing. Past the crossing their
    # slopes are smaller than that of the visible wall.
    tests = 0
    for b_exp in (8, 12, 20):
        beta = F(1, 1 << b_exp)
        s0, b = 1 - 20 * beta, 1 - 4 * beta
        eta = beta**2
        for H in (1, 4, 16, 64):
            for j in (1, 2, 3, 6, 16, 39, 64, 127, 256, 511):
                sf = s0**j
                lhs = sf * (b**j + 2 * beta * min(H, j) + 2 * eta)
                rhs = sf * (2 - b**j)
                check(max(lhs, rhs) <= 1 - 10 * beta, "future score at the crossing")
                check(sf * beta * min(H, j) < 1 and sf < 1, "slope comparison")
                tests += 1
    return tests


class QuantileGame:
    """Rational quantile and retention tests on two translated frames.

    The finite law uses order statistics and ratio 1/16. The single-scale
    proof uses Gaussian caps. This variant also reconstructs the centers.
    """

    def __init__(self, seed, frames=2):
        self.E, self.N, self.k = frames, 6, 3
        self.dilation = 1
        self.n, self.r = self.E * self.N + 2, 5
        self.zero = (0,) * (self.n + self.r)
        self.origin = self.zero[: self.n]
        self.basis = [tuple(int(i == j) for j in range(self.n)) for i in range(self.n)]
        self.a = F(1, 192)
        self.eta = F(1, 2**110)
        self.sigma = F(1, 2**180)
        self.far = 0
        self.ratio = F(1, 16)
        self.pad = F(1, 2**28)
        self.normal = False
        self.alpha = F(1, 2**36)
        self.large_scale = self.small_scale = self.graph_equalities = 0
        self.rng = rng = Random(seed)
        self.A = [tuple(F(rng.randint(-4, 4), 256) for _ in self.origin) for _ in range(self.r)]
        check(sum(dot(row, row) for row in self.A) < F(1, 4), "quantile graph")
        self.visible = []
        self.unused = []
        self.saved = []
        self.centers = [self.origin]
        self.ks = []
        self.choices = 0
        self.discards = 0
        self.later = 0
        self.atom_slots = 0
        self.base_checks = 0
        self.done = 0
        self.same = 0
        self.witnesses = 0
        self.active = set()
        self.mass = 0
        self.history = []
        self.win = set()
        self.R = set()
        self.scores = {}
        self.ref_cache = {}
        self.partial = []
        self.bundles = []
        self.max_eligible = []

    def direction(self, e, i):
        return self.basis[self.N * e + i]

    def weight(self, i):
        return 1 - F(i + 1, 2 * self.N)

    def S(self, e, j):
        return tuple(int(e * self.N <= i < e * self.N + j) for i in range(self.n))

    def atoms(self):
        P = []
        for s in product((-1, 1), repeat=self.N):
            v = [F(0)] * self.n
            v[:-2] = [F(i, 128) for i in s] * self.E
            for x, y in product((-2, -1, 0, 1, 2), repeat=2):
                P.append(tuple(v[:-2]) + (F(x, 32), F(y, 32)))
        return P

    def csum(self, e):
        c = self.origin
        for j in range(e):
            c = add(c, mul(4 * self.a * self.ratio**j, self.S(j, self.N)))
        return c

    def selected(self, e, i, b):
        g = sub(b, self.direction(e, i))
        check(dot(g, g) <= 16 and dot(b, b) <= 4, "finite list norms")
        check(all(abs(x) <= F(1, 8) for x in b[:-2]), "finite cross-products")
        check(abs(dot(self.S(e, i), g)) <= F(1, 8), "past strip")
        check(all(abs(dot(self.S(j, self.N), g)) <= F(1, 8) for j in range(e)), "final strip")
        check(
            all(
                sign1(
                    dot(g, u) - (h + linear) * self.dilation ** (e - f),
                    -root * self.dilation ** (e - f),
                    dot(u, u),
                )
                <= 0
                for f, u, h, linear, root in self.history
            ),
            "escaped historical inequality",
        )
        self.R.add(b)
        key = (e, i, len(self.bundles))
        self.bundles.append(b)
        self.scores[key] = g
        return key

    def initialize(self, e, i, basis):
        # Exact upper quantiles on a finite set of directions. The current
        # mark has no component in the new descent direction in this toy case.
        table = self.table
        if e:
            basis = basis + [self.centers[e]]

        checks = [
            linear_combination(a, basis, self.origin)
            for a in product(range(-2, 3), repeat=len(basis))
            if any(a)
        ]
        V = self.direction(e, i)
        check(all(dot(u, V) == 0 for u in checks), "finite current mark")
        # Keep all probability computations relative to the initial atom count.
        check(len(table) * 10 >= 9 * len(self.atoms0), "reference mass")
        indices = set()
        if not checks:
            indices.add(
                self.selected(e, i, self.atoms0[next(r for r in table if self.atoms0[r][-2] > 0)])
            )
            # This extra tie at the frame origin is erased after its stage.
            # It would falsely win later on an auxiliary direction.
            if i == 0:
                indices.add(self.selected(e, i, self.basis[-1]))
        for u in checks:
            vals = self.atom_values(u)
            ordered = sorted(((vals[b], j) for j, b in enumerate(table)), reverse=True)
            q, idx = ordered[self.p_count - 1]
            check(q > 0, "nonpositive quantile")
            check(
                sum(val >= q for val, _ in ordered) >= self.p_count
                and sum(val > q for val, _ in ordered) < self.p_count,
                "discrete quantile tails",
            )
            b = self.atoms0[table[idx]]
            g = sub(b, V)
            check(dot(g, u) == q, "quantile strike")
            if not any(self.bundles[x[2]] == b for x in indices):
                indices.add(self.selected(e, i, b))
            self.choices += 1
        self.partial = sorted(indices)
        self.win = set()
        self.base_law = list(table)

    def atom_values(self, u):
        if u not in self.ref_cache:
            nonzero = [(i, a) for i, a in enumerate(u) if a]
            from math import gcd

            den = 1
            for _, c in nonzero:
                den = den * c.denominator // gcd(den, c.denominator)
            coeff = [(j, int(c * den)) for j, c in nonzero]
            self.ref_cache[u] = [
                F(sum(r[j] * a for j, a in coeff), 128 * den) for r in self.int_atoms
            ]
        return self.ref_cache[u]

    def world(self, e, u):
        return add(self.centers[e], mul(self.ratio**e, u))

    def query(self, e, u, zshift=()):
        y = self.world(e, u)
        z = tuple(dot(row, y) for row in self.A)
        if zshift:
            z = add(z, zshift)
        return y + z

    def affine(self, name, replay=False):
        e, i, j = name
        c = self.csum(e) if replay else self.centers[e]
        g = sub(self.bundles[j], self.direction(e, i)) if replay else self.scores[name]
        t = self.ratio**e
        slope = mul(self.sigma * t * self.weight(i) / 16, g)
        const = self.sigma * t * t * self.weight(i) * self.a / 16
        return Cut(("affine", name), slope + (0,) * self.r, const - dot(slope, c))

    def public(self, x, graph_rows=None):
        result = [Cut("zero", self.zero)]
        q = dot(x, x)
        result.append(Cut("radial", self.zero, -F(1, 4), mul(F(1, 2), x), 1 / q if q else 0))
        for h in range(self.r) if graph_rows is None else graph_rows:
            v = mul(-1, self.A[h]) + tuple(int(j == h) for j in range(self.r))
            for sign_ in (1, -1):
                result.append(Cut(("graph", h, sign_), mul(F(sign_, 2), v)))
        return result

    def entire(self, x, current=None, put_back=False):
        scores = self.visible + ([] if current is None else self.partial)
        if put_back:
            scores = scores + self.unused
        result = self.public(x)
        for f in range(self.E if current is None else current + 1):
            result += [self.affine(name) for name in sorted(scores) if name[0] == f]
        return maximum(result, x)

    def direct(self, name, y, nominal):
        return nominal

    def allowance(self, e, residual):
        if self.normal:
            return self.alpha * max(self.a, residual / (self.sigma * self.ratio ** (2 * e)))
        return self.eta / self.ratio**e

    def send(self, e, i, u, step=0, zshift=()):
        x = self.query(e, u, zshift)
        y = x[: self.n]
        residual = [abs(x[self.n + h] - dot(self.A[h], y)) for h in range(self.r)]
        row = residual.index(max(residual))
        eligible = dot(x, x) <= 1 and max(residual) <= 2 * self.sigma
        tol = self.allowance(e, max(residual))
        threshold = self.ratio**e * tol
        if self.normal and eligible:
            t = self.ratio**e
            s = max(self.a, max(residual) / (self.sigma * t * t))
            replay_s = max(
                self.a, abs(x[self.n + row] - dot(self.A[row], y)) / (self.sigma * t * t)
            )
            check(s == replay_s, "unknown scale in one-row replay")
            yy = mul(1 / (t * s), y)
            zz = mul(1 / (t * s), x[self.n :])
            check(
                max(abs(zz[h] - dot(self.A[h], yy)) for h in range(self.r)) <= self.sigma * t,
                "normalized graph",
            )
            self.large_scale += s > self.a
            self.small_scale += s == self.a
        p = y
        for v in self.raw:
            p = sub(p, mul(dot(p, v) / dot(v, v), v))
        diff = dot(p, p)
        check((eligible and diff > threshold**2) == (step == 1), "wrong raw stage")
        if step == 1:
            self.raw.append(p)
            check(len(self.raw) <= self.k, "oversized raw mark")
            self.witnesses += 1
        if step == 2:
            check(eligible and diff == threshold**2, "wrong equality case")
            self.same += 1
            self.graph_equalities += int(self.normal and max(residual) > 0)
        if eligible:
            p = u
            for v in self.raw:
                p = sub(p, mul(dot(p, v) / dot(v, v), v))
            check(dot(p, p) <= tol**2, "uncovered local query")
            H = max(dot(self.scores[b], u) for b in self.partial)
            self.far += int(dot(u, u) > 1)
            check(H >= -8 * tol, "insufficient upper tail")
            vals = self.atom_values(u)
            gapsq = dot(u, u)
            linear, root = (20 * tol, 0) if self.normal else (self.pad, self.pad)
            # The full table includes atoms lost before this stage. Charge
            # each test against the same stage-start law, even after a cut.
            self.atom_slots += len(vals)
            killed = set()
            for r in self.base_law:
                self.base_checks += 1
                if vals[r] > H + linear and sign1(vals[r] - H - linear, -root, gapsq) > 0:
                    killed.add(r)
            check(len(killed) <= self.p_count, "one-step probability charge")
            self.table = [r for r in self.table if r not in killed]
            self.history.append((e, u, H, linear, root))
            self.max_eligible.append((e, i, u, H, linear, root))
        val, cut = self.entire(x, e)
        gap = self.sigma * self.ratio ** (2 * e) * self.a / 128
        check(cmp(val, (gap, 0, 0)) > 0, "gap at the current scale")
        self.saved.append((x, val, cut))
        if isinstance(cut.kind, tuple) and cut.kind[0] == "affine":
            key = cut.kind[1]
            if key in self.partial:
                check(eligible, "ineligible hidden winner")
                self.win.add(key)
            else:
                self.later += 1
            self.active.add("affine")
            replay = self.affine(key, True)
        else:
            self.active.add(cut.kind if isinstance(cut.kind, str) else cut.kind[0])
            _, replay = maximum(self.public(x, (row,)), x)
        check(
            cmp(replay.at(x), val) == 0
            and cut.a == replay.a
            and cut.u == replay.u
            and cut.q == replay.q,
            "pair replay",
        )
        # Direct evaluation without the supporting-plane representation.
        local = []
        for f in range(e + 1):
            t = self.ratio**f
            a = mul(1 / t, sub(y, self.centers[f]))
            for name in self.visible + self.partial:
                if name[0] == f:
                    val0 = self.weight(name[1]) * (self.a + dot(self.scores[name], a))
                    local.append((self.direct(name, y, self.sigma * t * t * val0 / 16), 0, 0))
        values = local + [(0, 0, 0), (-F(1, 4), F(1, 2), dot(x, x)), (max(residual) / 2, 0, 0)]
        check(min(cmp(val, v) for v in values) == 0, "direct objective value")
        if self.unused and cmp(self.entire(x, e, put_back=True)[0], val) > 0:
            self.discards += 1

    def check_final_tie(self):
        """Distinguish the completed oracle's row order from interpolation."""
        x = self.origin + (F(1, 4), F(1, 4)) + (0,) * (self.r - 2)
        value = (F(1, 8), 0, 0)
        branches = {c.kind: c for c in self.public(x)}
        first, second = (branches[("graph", j, 1)] for j in (0, 1))
        for j, branch in enumerate((first, second)):
            unit = tuple(int(h == j) for h in range(self.r))
            check(branch.a == mul(F(1, 2), mul(-1, self.A[j]) + unit), "positive row slope")
            check(branch.at(x) == value, "positive row value at completed tie")
        actual, chosen = self.entire(x)
        check(cmp(actual, value) == 0 and chosen.kind == first.kind, "row 0 must win")
        # Both branches occur in the final maximum and hence support it
        # globally at x. Keep these singleton controls outside the ledger.
        check(audit_surd([(x, value, first)], self.entire) == 1, "correct tie rejected")
        check(audit([(x, value[0], second.a)]) == 1, "row 1 interpolation failed")
        try:
            audit_surd([(x, value, second)], self.entire)
        except AssertionError as exc:
            coord = next(j for j, (a, b) in enumerate(zip(second.a, first.a)) if a != b)
            expected = ("completed tie rule slope", 0, coord, second.kind, first.kind)
            check(exc.args == (expected,), ("unexpected tie rejection", exc.args))
        else:
            raise AssertionError("row 1 accepted instead of row 0 at completed tie")

    def play(self):
        self.atoms0 = self.atoms()
        self.rng.shuffle(self.atoms0)
        self.p_count = 7
        self.table = list(range(len(self.atoms0)))
        self.int_atoms = [tuple(int(v * 128) for v in atom) for atom in self.atoms0]
        check(
            all(mul(F(1, 128), ints) == atom for ints, atom in zip(self.int_atoms, self.atoms0)),
            "reference grid",
        )
        for e in range(self.E):
            aux, aux2 = self.basis[-1], self.basis[-2]
            for i in range(self.N):
                if i % self.k == 0:
                    self.raw = [self.centers[e]] if dot(self.centers[e], self.centers[e]) else []
                    basis = []
                    self.initialize(e, i, basis)
                    self.send(e, i, self.origin)
                    self.send(e, i, mul(self.allowance(e, F(0)), aux2), 2)
                    if self.normal:
                        h = 3 * self.a * self.sigma * self.ratio ** (2 * e)
                        self.send(e, i, mul(self.allowance(e, h), aux2), 2, (h, 0, -h, 0, 0))
                    self.send(e, i, self.origin, zshift=(self.sigma, -self.sigma, 0, 0, 0))
                    self.send(e, i, self.origin, zshift=(0, 0, 3 * self.sigma, 0, 0))
                    self.send(e, i, mul(F(6, 5), aux2), zshift=(0, 3 * self.sigma, 0, 0, 0))
                    self.send(e, i, mul(F(4) / self.ratio**e, aux2))
                    if e:
                        self.send(e, i, mul(-1 / self.ratio**e, self.centers[e]))
                else:
                    Y = add(
                        mul(4 * self.a, self.S(e, i)),
                        mul(F(1, 16), aux if i % self.k == 1 else aux2),
                    )
                    basis.append(Y)
                    self.initialize(e, i, basis)
                    self.send(e, i, Y, 1)
                    self.send(e, i, add(Y, mul(self.allowance(e, F(0)), self.direction(e, i))), 2)
                    for a in product(range(-2, 3), repeat=len(basis)):
                        if any(a):
                            u = linear_combination(a, basis, self.origin)
                            self.send(e, i, u)
                    self.send(e, i, Y, zshift=(0, -self.sigma, 0, 0, 0))
                    self.send(e, i, mul(F(40), Y))
                self.visible += sorted(self.win)
                self.unused += [b for b in self.partial if b not in self.win]
                self.ks.append((e, i, len(self.partial), len(self.win)))
                self.partial = []
            self.mass = len(self.atoms0) - len(self.table)
            check(len(self.table) * 10 >= len(self.atoms0) * 9, "final reference mass")
            s = self.S(e, self.N)
            for name in self.visible:
                if name[0] < e:
                    check(dot(self.scores[name], s) <= F(1, 8), "shift in a later frame")
                if name[0] == e:
                    g = self.scores[name]
                    check(dot(g, s) <= F(-3, 8), "final pair shift")
                    check(
                        dot(g, sub(s, self.S(e, name[1] + 1))) <= F(1, 8),
                        "future direction influence",
                    )
            self.centers.append(self.world(e, mul(4 * self.a, s)))
            check(self.centers[e + 1] == self.csum(e + 1), "center from list indices")
        for e, i, u, H, linear, root in self.max_eligible:
            for b, g in self.scores.items():
                if b[:2] > (e, i):
                    factor = self.dilation ** (b[0] - e)
                    check(
                        sign1(dot(g, u) - factor * (H + linear), -factor * root, dot(u, u)) <= 0,
                        "old cut",
                    )
                    t = self.ratio ** (b[0] - e)
                    center = mul(1 / self.ratio**e, sub(self.centers[b[0]], self.centers[e]))
                    check(abs(dot(g, center)) <= self.a / (2 * (1 - self.ratio)), "shift product")
                    val = self.weight(b[1]) * t * (t * self.a + dot(g, sub(u, center)))
                    check(val < self.weight(i) * (self.a + H), "old winner displaced")
                    self.done += 1
        opt = self.centers[-1]
        opt += tuple(dot(row, opt) for row in self.A)
        check(
            dot(opt, opt) < F(1, 4) and cmp(self.entire(opt)[0], (0, 0, 0)) == 0, "terminal center"
        )
        self.saved.append((opt, (0, 0, 0), Cut("minimum", self.zero)))
        check(self.far and self.active >= {"radial", "graph", "affine"}, "missing winner type")
        check(
            self.discards and self.same and self.witnesses and self.later and self.done,
            "empty stage coverage",
        )
        check(
            self.mass > 0 and any(s >= 2 for _, _, _, s in self.ks),
            "no active cuts or no split replies",
        )
        self.check_final_tie()
        # The unused affine plane tied only in the temporary stage. Test
        # deletion, a perturbed value and a missing winner separately.
        name = self.visible[0]
        idx = next(i for i, (_, _, c) in enumerate(self.saved) if c.kind == ("affine", name))
        x, val, g = self.saved[idx]
        bad = self.affine(next(q for q in self.unused if q[:2] == name[:2]))
        check(cmp(val, bad.at(x)) == 0 and bad.a != g.a, "discarded stage tie missing")
        for witness in ((x, val, bad), (x, add_root_offset(val, self.sigma / 2**90), g)):
            try:
                audit_surd([witness], self.entire)
            except AssertionError:
                continue
            raise AssertionError("incorrect exact reply accepted")
        active = self.visible
        self.visible = [b for b in active if b != name]
        val2, _ = self.entire(x)
        self.visible = active
        check(cmp(val, val2) > 0, "missing affine stage did not change its opening value")
        return audit_surd(self.saved, self.entire)


class OrthogonalGame(QuantileGame):
    """Discrete dilation, orthogonal steps and rounded intercepts.

    The first list is nonorthogonal. Only the steps toward the optimizer
    use projections. Intercepts are rounded before the first reply.
    """

    def __init__(self, seed):
        super().__init__(seed, frames=3)
        self.ratio = F(1, 4096)
        self.dilation = 100
        self.omega = F(1, 2**72)
        self.sigma = F(1, 2**224)
        self.tags = {}
        self.residuals = {}
        self.intercepts = {}
        self.planes = {}
        self.restored = []
        self.projections = 0
        self.rank_tests = 0
        self.nonzero_errors = 0
        self.negative_intercepts = 0
        self.intercept_replays = 0

    def initialize(self, e, i, basis):
        if e and not i:
            before = len(self.table)
            # Compute the new reference law directly, intersecting all earlier
            # constraints dilated by the corresponding powers of M.
            restored_table = []
            checks = [
                (
                    self.atom_values(u),
                    dot(u, u),
                    (H + linear) * self.dilation ** (e - f),
                    root * self.dilation ** (e - f),
                )
                for f, _, u, H, linear, root in self.max_eligible
            ]
            for j, atom in enumerate(self.atoms0):
                ok = all(
                    table[j] <= t or sign1(table[j] - t, -b, norm) <= 0
                    for table, norm, t, b in checks
                )
                if ok:
                    check(
                        all(
                            abs(sum(atom[f * self.N : f * self.N + a]))
                            <= F(self.dilation ** (e - f), 8)
                            for f in range(e)
                            for a in range(1, self.N + 1)
                        ),
                        "dilated strip",
                    )
                    restored_table.append(j)
            check(set(self.table) <= set(restored_table), "dilation lost atoms")
            self.table = restored_table
            self.restored.append(len(self.table) - before)

        u = self.direction(e, i)
        v = add(u, mul(F(1, 32), self.direction(e, i - 1))) if i else u
        self.tags[e, i] = v
        orth = v
        for h in range(i):
            p = self.direction(e, h)
            check(dot(u, self.tags[e, h]) == 0, "later step hit past direction")
            orth = sub(orth, mul(dot(p, orth), p))
        check(orth == u and dot(u, u) == 1 and dot(v, v) <= 4, "Gram-Schmidt step")
        self.projections += v != u
        super().initialize(e, i, basis)

    def selected(self, e, i, b):
        if b == self.basis[-1]:
            b = mul(F(1, 2), b)
        key = super().selected(e, i, b)
        g = self.scores[key]
        v = self.tags[e, i]
        r = add(g, v)
        self.residuals[key[2]] = r
        check(
            dot(r, r) <= F(4, 5) and dot(g, self.direction(e, i)) <= F(-5, 8),
            "own-step slope or residual size",
        )
        check(all(abs(dot(g, self.S(e, j))) <= F(1, 8) for j in range(i + 1)), "every prefix strip")
        for f in range(e):
            check(
                all(
                    abs(dot(g, self.S(f, j))) <= F(self.dilation ** (e - f), 8)
                    for j in range(self.N + 1)
                ),
                "old prefix strips",
            )
        t = self.ratio**e
        intercept = t * self.weight(i) * (t * self.a - dot(g, self.centers[e])) / 8
        tag = intercept // self.omega
        check(type(tag) is int and abs(tag) <= 2**72, "signed intercept budget")
        self.intercepts[key] = tag
        self.nonzero_errors += self.omega * tag != intercept
        self.negative_intercepts += tag < 0
        self.planes[key] = Cut(
            ("affine", key),
            mul(self.sigma * t * self.weight(i) / 16, g) + (0,) * self.r,
            self.sigma * self.omega * tag / 2,
        )
        return key

    def affine(self, name, replay=False):
        if not replay:
            return self.planes[name]
        # There is no center or step data in the key.
        e, i, j = name
        g = sub(self.residuals[j], self.tags[e, i])
        slope = mul(self.sigma * self.ratio**e * self.weight(i) / 16, g)
        self.intercept_replays += 1
        return Cut(
            ("affine", name),
            slope + (0,) * self.r,
            self.sigma * self.omega * self.intercepts[name] / 2,
        )

    def direct(self, name, y, nominal):
        # Recover the rounding error independently from the unrounded value.
        e, i, _ = name
        linear = self.sigma * self.ratio**e * self.weight(i) * dot(self.scores[name], y) / 16
        unit = self.sigma * self.omega / 2
        rounded = nominal - (nominal - linear) % unit
        check(0 <= nominal - rounded < unit, "floor direction")
        return rounded

    def finish(self):
        check(
            all(self.restored)
            and self.intercept_replays
            and self.nonzero_errors
            and self.negative_intercepts,
            "dilation, signed rounding or replay never used",
        )
        # Verify the same- and cross-frame residual inequalities, and the
        # absolute scaled comparisons for *every* future key, discarded or kept.
        for name in self.visible:
            e, i, j = name
            for f in range(e, self.E):
                later = self.S(f, self.N)
                if e == f:
                    later = sub(later, self.S(e, i + 1))
                check(dot(self.residuals[j], later) <= F(1, 8), "accumulated residual")
                if f > e:
                    check(
                        abs(dot(self.tags[e, i], later)) <= 2 ** (f - e + 1), "old direction bound"
                    )
        for e, i, u, H, linear, root in self.max_eligible:
            x = self.query(e, u)
            best = max(cut.at(x)[0] for name, cut in self.planes.items() if name[:2] == (e, i))
            for key, cut in self.planes.items():
                if key[:2] <= (e, i):
                    continue
                if key[0] > e:
                    M = self.dilation ** (key[0] - e)
                    check(
                        sign1(dot(self.scores[key], u) - M * (H + linear), -M * root, dot(u, u))
                        <= 0,
                        "dilated test",
                    )
                    # Stronger than just testing containment under one winner.
                    check(cut.at(x)[0] < best / 2, "far rounded frame")
                else:
                    check(cut.at(x)[0] < best * (1 - F(1, 5 * self.N)), "rounded local margin")
                self.rank_tests += 1
        # A one-quantum corruption of a winning intercept must be detectable.
        x, val, cut = next(
            (x, val, cut)
            for x, val, cut in self.saved
            if isinstance(cut.kind, tuple) and cut.kind[0] == "affine" and cut.kind[1][0] >= 1
        )
        key = cut.kind[1]
        honest = self.intercept_replays
        self.intercepts[key] += 1
        corrupted = self.affine(key, True)
        self.intercepts[key] -= 1
        corrupt = self.intercept_replays - honest
        check((honest, corrupt) == (216, 1), ("intercept reconstructions", honest, corrupt))
        check(cmp(corrupted.at(x), val) > 0, "one-unit intercept change")
        try:
            audit_surd([(x, corrupted.at(x), corrupted)], self.entire)
        except AssertionError as exc:
            check(exc.args == (("exact completed value", 0, cut.kind),), "wrong intercept rejection")
        else:
            raise AssertionError("rounded corruption went undetected")
        return (
            self.choices,
            self.rank_tests,
            self.projections,
            self.restored,
            self.nonzero_errors,
            self.negative_intercepts,
            self.discards,
            honest,
            corrupt,
        )


def test_orthogonal(seed):
    game = OrthogonalGame(seed)
    pairs = game.play()
    return pairs, game.finish()


def sliced_game(seed=900):
    """Scaled columns and rounded offsets on fixed rational data.

    The scale is recovered from one row. No uniform Gaussian lists are built.
    """
    game = OrthogonalGame(seed)
    game.normal = True
    n = game.play()
    stats = game.finish()
    check(game.large_scale and game.small_scale and game.graph_equalities == 6, "scaled coverage")
    return n, stats + (game.small_scale, game.large_scale, game.graph_equalities)


def slice_checks():
    """Exact planar contractions on sections of a convex body with rational vertices.
    The tail and marginal estimates for the Gaussian law are analytic.
    """
    grids = list(product(range(-9, 10), repeat=2))
    points = [(F(x, 24), F(y, 24)) for x, y in grids if x * x + y * y <= 81]
    weights = [F(1, 1 + 64 * dot(p, p)) for p in points]

    # Fibers are intervals. Restrict their lengths by a convex superlevel condition.
    def fiber(x):
        return max(-F(1, 5), x[0] - F(1, 4), 2 * x[1] - F(1, 4)), min(
            F(1, 6), F(1, 3) - x[0], F(1, 4) + x[1]
        )

    def feasible(x):
        lo, hi = fiber(x)
        return hi - lo >= F(1, 12) and dot(x, x) <= F(9, 64)

    total = caps = 0
    for a, b in product(range(-2, 3), repeat=2):
        if a == b == 0:
            continue
        good = sorted([dot(p, (a, b)) for p in points if feasible(p)])
        q = good[-16]
        cap = [(p, w) for p, w in zip(points, weights) if feasible(p) and dot(p, (a, b)) >= q]
        mass = sum(w for p, w in cap)
        bar = mul(1 / mass, linear_combination([w for _, w in cap], [p for p, _ in cap], (0, 0)))
        check(feasible(bar) and dot(bar, (a, b)) >= q, "barycenter outside cap")
        for shrink in (F(1, 7), F(1, 101), F(1, 10000)):
            reduced = set()
            for p, _ in cap:
                t = add(bar, mul(shrink, sub(p, bar)))
                check(dot(t, (a, b)) >= q and feasible(t), "contraction lost cap or fiber")
                reduced.add(t)
                total += 1
            check(len(reduced) == len(cap), "noninjective contraction")
        caps += 1
    return caps, total


def slice_profiles():
    # Integer bounds for projected contraction and sample schedules at
    # high and polynomial precision, with explicit choices of constants.
    count = 0
    for ell in (4096, 16384, 65536):
        D = 1 << ell
        n = D // 2
        for k in (1000, ell * 1000, (n // (2 * 10**9)), n // (2 * 10**9) + 1):
            if 2 * 10**9 * k > n:
                check(k * 10**11 > D, "unlimited-memory threshold")
                continue
            N = k * (n // (k * 10**9))
            check(10 * (4 * N + k) <= n and N >= 2 * k, "extended projection budget")
            for j in (0, 1, k // 2, k):
                # ||bar x||^2 <= 48 ell/n. Bound the sum of three factors
                # by 3 times the sum of squares. Multiply by n*ell.
                rhs = 3 * (48 * ell**2 + (j + ell) // 10000 + 1 + j)
                check(4 * rhs <= n and rhs <= 160 * (j + ell**2), "small-component bound")
                for R in (ell, ell * ell // 200, D):
                    m = D * R * (k // 1000 - 1)
                    G = k * R + ell**2
                    q = D * k * R // (10**14 * G)
                    T = q // 3
                    check(T > 0 and N // k * T * (R // 12) > 0, "high-precision stages")
                    charge = m + 10**10 * (q * G + k * ell)
                    check(
                        8 * charge < D * k * R and 3 * charge < (q - T) * 10**18 * G,
                        "high-precision stop count",
                    )
                    check(2 * (D // 2 - T - q) * k * R > 3 * charge, "high-precision residual rows")
                    count += 1
            for nu in (F(1, 10), F(1, 2), F(9, 2), F(10)):
                L0 = int((2 + nu) * ell) + 1
                P = int(L0 * min(F(1, 100), nu / (10 * (2 + nu))))
                E = P // 12
                G = k * (P + ell) + ell**2
                m = D * P * (k // 1000 - 1)
                q = D * k * P // (10**14 * G)
                T = q // 3
                charge = m + 10**10 * (q * G + k * ell) + T * ell
                check(E > 0 and 12 * (E - 1) <= P <= ell, "polynomial-accuracy frames")
                check(
                    T > 0 and 8 * charge < D * k * P and 3 * charge < (q - T) * 10**18 * G,
                    "polynomial-accuracy schedule",
                )
                check(
                    3 * P + 2 * ell + 80 < L0 and 3 * P <= F(3, 10) * (L0 - 2 * ell),
                    "polynomial-accuracy gap",
                )
                check(20 * (P + ell) > 2 * P + 2 * ell + 50, "polynomial-accuracy intercept rounding")
                check(50 * (P + ell) > 3 * ell + 2 * P + 100, "polynomial-accuracy graph rounding")
                check(2 * (D // 2 - T - q) * k * P > 3 * charge, "polynomial-accuracy residual rows")
                count += 1
    return count


def frozen_directions():
    # Age 1 reaches 2 after eight steps, age 2 reaches 4 after sixteen.
    # Each subsequent projection removes a nonzero component along the
    # still-unvisited part of an old vector. All coordinates are rational.
    n = 64
    axes = [tuple(F(j == i) for j in range(n)) for i in range(n)]
    zero = (F(0),) * n
    old = [
        (1, tuple(F(0 <= j < 12, 4) for j in range(n))),
        (2, tuple(F(12 <= j < 32, 4) for j in range(n))),
    ]
    terms = [(i, v) for i, v in old]

    def J(s):
        return sum(F(1, 4**h) * dot(v, s) ** 2 for h, v in terms)

    S, basis, frozen_steps = zero, [], 0
    for h, offset, length in ((1, 0, 8), (2, 12, 16)):
        for j in range(length + 1):
            projected = [v for age, v in old if abs(dot(v, S)) >= 2**age]
            check(len(projected) <= J(S), "energy packing")
            if j < length:
                v = u = axes[offset + j]
            else:
                tail = axes[offset + length : offset + length + 4]
                u = linear_combination((F(1, 2), F(-1, 2), F(1, 2), F(-1, 2)), tail, zero)
                v = add(u, mul(F(1, 2), old[h - 1][1]))
                check(old[h - 1][1] in projected, "threshold was not frozen")
                frozen_steps += 1
            # v-u belongs to the old span and u is perpendicular to it.
            check(all(dot(u, p) == 0 for p in basis + projected), "orthogonal remainder")
            check(v == u or sub(v, u) == mul(F(1, 2), projected[-1]), "projection identity")
            check(dot(u, u) == 1 and dot(v, v) <= 4, "frozen projection length")
            Z = add(S, u)
            check(J(Z) <= J(S) + 1, "quadratic energy increment")
            check(all(dot(S, p) == dot(Z, p) for p in projected), "old projection changed")
            check(all(abs(dot(Z, w)) <= 2 ** (age + 1) for age, w in old), "old direction growth")
            basis.extend((v, u))
            S = Z
    check(J(S) == 2 and frozen_steps == 2, "two-age final state")
    return frozen_steps


def orthogonal_profiles():
    """Stress a larger list budget b*(k*ell+b) and its offset schedules.

    The short-tape proof uses b*(k+b) with b=O(ell). The last b below
    also tests a size outside that regime. These are auxiliary estimates.
    """
    rho, M = F(1, 4096), 100
    check(
        rho / M + 1 / (2 * (1 - rho / M)) < 1 and 2 * rho * M < F(1, 4),
        "dilation and scale contraction",
    )
    check(4 * (4 * rho / (1 - 2 * rho) + rho / (8 * (1 - rho))) < F(1, 4), "old shifts")
    count = 0
    for ell in (1024, 4096, 16384):
        D = 1 << ell
        n = D // 2
        for b in (ell, 5 * ell, 1 << (ell // 8)):
            for k in (1000, 1 << (ell // 3), 1 << (ell // 2)):
                L = b * (k * ell + b)
                N = k * (n // (10**9 * k))
                lam = 400 * b
                check(8 * N < n and N >= k and 10**10 * L < n, "projection and list budgets")
                check(4 * 8**2 <= b, "residual on own step")
                check(
                    8 * ((4 * b + 1) * n * b + N * 16 * lam**2) < lam * n * b, "joint potential"
                )
                check(128 * 1000 * N < n, "strip maximal inequality")
                for R in (ell, ell**2 // 200, D):
                    E = R // 12
                    m = D * R * (k // 1000 - 1)
                    q = D * min(L, k * R) // (10**14 * L)
                    T = q // 3
                    cost = 10**10 * (q * (L + R) + k * ell + b)
                    shift_exp = 10**18 * max(k * R, L)
                    check(q > T > 0 and (m + cost) * 8 < D * k * R, "list and schedule bits")
                    check((q - T) * shift_exp > 3 * D * k * R, "offset cost")
                    check(
                        E > 0 and 12 * (E - 1) <= R and 12 * R - 12 * (E - 1) >= 8 * ell,
                        "translated frame length",
                    )
                    check(16 * R + 24 * (E - 1) + 2 * ell + 50 < shift_exp // 2, "offset gap")
                    check(8 * R > 24 * (E - 1) + 2 * ell + 50, "signed intercept error")
                    check(16 * R + 24 * (E - 1) + ell + 50 < 100 * R, "terminal gap")
                    check(E * N * q <= (D**3) * k, "retained scores")
                    count += 1
    return count


def add_root_offset(value, shift):
    return (value[0] + shift, *value[1:])


def linear_combination(coeff, basis, base):
    for a, b in zip(coeff, basis):
        base = add(base, mul(a, b))
    return base


def quantile_tests(seed=360):
    ex = QuantileGame(seed)
    pairs = ex.play()
    return pairs, (
        ex.choices,
        len(ex.max_eligible),
        ex.atom_slots,
        ex.base_checks,
        ex.done,
        ex.discards,
        ex.mass,
        ex.witnesses,
        ex.same,
        ex.far,
    )


def quantile_profiles():
    """Translated-frame variant with ratio 1/16 and a center replay cost.

    Check scalar margins and raw witness dimension without sampling nets.
    """
    count = 0
    for ell in (1024, 4096, 16384):
        D = 1 << ell
        n = r = D // 2
        c_den = 10**9
        list_cost = 10**7
        T0 = D // (32 * list_cost)
        for R in (ell, ell * ell // 200, D):
            E = R
            for k in (1000, 1 << (ell // 3), 1 << (ell - ell.bit_length() - 80)):
                N = k * (n // (c_den * ell * k))
                m = (k // 1000 - 1) * D * R
                check(0 < N <= n // (ell * c_den) and k <= N and N % k == 0, "frame length")
                check(
                    8 * E <= 8 * R and 12 * R - 4 * (E - 1) >= 8 * ell,
                    "translated local error",
                )
                check(24 * R + ell // 2 + 14 < 100 * R, "quantile gap")
                check(120**2 * D <= 1 << (6 * min(R, ell)), "raw density")
                check(
                    n >= 1280 * N * 100 * ell and n >= 10240 * N * 100 * ell, "Gaussian tail charge"
                )
                check(400 * ell * n > 8 * (3 * ell * n + 16 * (400 * ell) ** 2 * N), "potential")
                check(10**7 * N**3 < D**8 and 2**18 * N < D**2, "height comparison")
                check(2**15 * N**3 < D**4, "single-frame slack")
                guess = m + list_cost * (E * N * k * ell + T0 * k * ell + E * ell + k * ell)
                check(guess < (r - T0) * k * R // 3, "winner and center replay")
                check(E * N * T0 // k <= D**3, "history budget")
                check(8 * list_cost * k * ell < n, "list order")
                check(3 * E < 4 * R, "frame reserve")
                check(4 * N < D**3 and 9 * D < D**8 // 2, "distant query slack")
                rho = F(1, 16)
                check(
                    rho + 1 / (2 * (1 - rho)) < 1 and rho * (1 + F(2, D**3)) < F(1, 2),
                    "frame comparison",
                )
                count += 1
    return count



def check_stream_rounding():
    """Exhaust the free signs on short adaptive streams, using exact inverses."""
    from itertools import product as choices

    def inverse(matrix):
        n = len(matrix)
        rows = [list(row) + [F(i == j) for j in range(n)] for i, row in enumerate(matrix)]
        for j in range(n):
            check(rows[j][j] > 0, "positive pivot")
            rows[j] = [v / rows[j][j] for v in rows[j]]
            for i in range(n):
                if i != j:
                    rows[i] = list(sub(rows[i], mul(rows[i][j], rows[j])))
        return [row[n:] for row in rows]

    def trace(matrix):
        return sum(row[i] for i, row in enumerate(matrix))

    def barrier(d, old, extra):
        r = 4*d + 2*len(old) + extra
        return inverse([[F(r*(i == j) - sum(z[i]*z[j] for z in old))
                         for j in range(d)] for i in range(d)])

    steps = switches = 0
    for d in (3, 5):
        levels = (d-1).bit_length()
        blocks = [[] for _ in range(levels)]
        errors = []
        for i in range(3*d+1):
            w = [F((19*i + 13*j) % 23 - 11, 19) +
                 (errors[-1][j]/3 if errors else 0) for j in range(d)]
            y = [(-1)**(i+j) * (j+1) for j in range(d)]
            a = [int((x * 2**levels) // 1) if t >= 0 else
                 -int((-x * 2**levels) // 1) for x, t in zip(w, y)]
            for j in reversed(range(levels)):
                old = blocks[j]
                if len(old) == (d+2**j-1)//2**j:
                    old.clear()
                before = barrier(d, old, 0)
                after = barrier(d, old, 2)
                gap = trace(before) - trace(after)
                scores = []
                for z in choices(*[(-1, 1) if x % 2 else (0,) for x in a]):
                    v = [dot(row, z) for row in after]
                    scores.append((dot(v, v) + gap*dot(v, z), z))
                check(sum(t for t, _ in scores)*4 <= 3*gap*len(scores), "barrier mean")
                z = next(z for t, z in scores if 4*t <= 3*gap)
                if dot(z, y) > 0:
                    z = mul(-1, z)
                    switches += 1
                old.append(z)
                check(trace(barrier(d, old, 0)) <= trace(before) <= F(1,4), "trace")
                check(all(x % 2 == 0 for x in add(a, z)), "even lattice")
                a = [x//2 for x in add(a, z)]
                steps += 1
            e = sub(a, w)
            errors.append(e)
            check(max(map(abs,e)) <= 1 and dot(e, y) <= 0, "directed rounding")
            # Positive definiteness verifies a strict spectral upper bound.
            inverse([[F(32**2*(3*d+1)*(k == l)) -
                      sum(row[k]*row[l] for row in errors)
                      for l in range(d)] for k in range(d)])
    check(switches > 0, "no sign reversal")
    return steps


def check_disclosures():
    """Compare exact history fibers with the interval rule, allowing ties."""
    from collections import defaultdict
    grid = tuple(F(i, 4) for i in range(-4, 5))
    states = {(): list(product(grid, repeat=3))}
    tested = 0
    for step in range(3):
        new = defaultdict(list)
        for history, candidates in states.items():
            marg = [set(x[j] for x in candidates) for j in range(3)]
            check(set(product(*marg)) == set(candidates), "product posterior")
            seen = set(j for _, hits in history for j, _ in hits)
            y = (F(step, 8), F(len(seen), 4), -(history[-1][0] if history else F(0)))
            cut = F(1, 8)
            for x in candidates:
                scores = [abs(y[j]-x[j]) for j in range(3)]
                best = max(scores)
                hits = tuple((j, x[j]) for j, t in enumerate(scores) if t >= best-cut)
                new[history+((best,hits),)].append(x)
                tested += 1
        for history, candidates in new.items():
            target = [set(grid) for _ in range(3)]
            seen = set()
            for i, (best, hits) in enumerate(history):
                y = (F(i, 8), F(len(seen), 4), -(history[i-1][0] if i else F(0)))
                for j, coord in hits:
                    target[j].intersection_update({coord})
                    seen.add(j)
                for j in set(range(3))-seen:
                    target[j] = {x for x in target[j] if abs(x-y[j]) < best-cut}
            check(set(product(*target)) == set(candidates), "strict survival")
        states = new
    return tested


def check_sampling_and_crossing():
    """Small row omissions and both affine bounds at the comparison point."""
    from itertools import combinations
    trials = 0
    for r in (12, 18):
        for j in range(1, 4):
            subsets = list(combinations(range(r), j))
            for m in range(r//6+1):
                misses = sum(not set(range(m)).intersection(x) for x in subsets)
                check(misses * 4**j >= len(subsets) * 3**j, "omission probability")
                trials += 1
    for tau in (F(1,128), F(1,512), F(1,1024)):
        for q in (1, 2, 4, 8, 16):
            d, h = (1-20*tau)**q, (1-4*tau)**q
            # h_i and d_i normalized to one. Test both half-lines at their endpoints.
            for w in (F(0), F(3,2), F(3), F(4), F(32)):
                visible = max(1-tau*w/2, (w-1)/2)
                check(max(d*(h+tau*w/2), d*(w-h)/2) <=
                      (1-10*tau)*visible, "future scores")
                trials += 1
    return trials


if __name__ == "__main__":
    extras = (check_stream_rounding(), check_disclosures(), check_sampling_and_crossing())
    check(extras == (68, 2187, 96), ("additional finite examples", extras))
    print("Stream coarsenings, box histories and sampling/crossing tests:", extras)
    from collections import Counter

    count = exposure_test() + exact_difference_test() + polyhedral_test()
    print(
        "Basic audit:",
        count,
        "ordered support tests,",
        negative_tests() + 4,
        "corruptions rejected.",
    )
    ledger = Counter(basic=count)
    for ex in (
        GraphExample(),
        GroupedExample(),
        FixedExample(),
        GeometricExample(True),
        GeometricExample(False),
    ):
        if isinstance(ex, FixedExample):
            pairs, branches = stronger_tests(ex)
        else:
            pairs, branches = graph_tests(ex, isinstance(ex, GroupedExample))
        ledger["geometric" if isinstance(ex, GeometricExample) else "walls"] += pairs
        print(type(ex).__name__, "L =", ex.L, pairs, "ordered support tests.", branches)
        if isinstance(ex, GroupedExample):
            print(
                "Active caps:",
                sorted({a for a, _ in ex.wall_cases}),
                "Free-ball cases:",
                sorted({b for _, b in ex.wall_cases}),
            )
    print("Greedy potential test, largest absolute prefix:", potential_test())
    for fixed in (False, True):
        pairs, branches = normalized_tests(fixed)
        ledger["normalized"] += pairs
        print(
            "Normalized individual strips" if fixed else "Normalized group strips", pairs, branches
        )
    patch = test_old_patches()
    ledger["earlier supports"] += patch
    paths, pairs = test_simulation()
    coded = coded_rows_test()
    ledger["branching"] += pairs
    ledger["coded rows"] += coded
    print(
        "Guessed row paths:",
        paths,
        "support checks:",
        pairs,
        "old patch tests:",
        patch,
        "coded reads:",
        coded,
    )
    profiles = power_two_test(), marked_norm_profiles(), quantile_profiles(), orthogonal_profiles()
    check(profiles == (87, 27, 27, 81), ("dyadic profile counts", profiles))
    gram = gram_volume_tests()
    check(gram == 54 and paths == 1458, ("determinants or paths", gram, paths))
    print("Gram determinants:", gram, "dyadic profiles:", sum(profiles), profiles)
    posterior_pad_test()
    ranks, pairs = finite_marking_test()
    crossings = crossing_checks()
    check(ranks == (14400, 1968, 16) and crossings == 120, ("ranks or crossings", ranks, crossings))
    ledger["marking"] += pairs
    print(
        "All-state ranks 0,1,2:",
        ranks,
        "Extra support checks:",
        pairs,
        "Crossings:",
        crossings,
    )
    for grouped in (False, True):
        pp, ss, ties = shifted_tests(grouped)
        check(ties == 14, ("pre-averaging center ties", ties))
        ledger["local"] += pp
        ledger["smooth"] += ss
        print("Shifted neighborhood and smooth supports:", pp, ss, "exact center ties:", ties)
    schedules, probes, pairs = schedule_test()
    check((schedules, probes) == (134, 155520), ("row schedules", schedules, probes))
    ledger["row schedules"] += pairs
    print("Shift schedules:", schedules, "neighborhood probes:", probes, "support checks:", pairs)
    for normalized in (False, True):
        pairs, changes, equality = block_trigger_test(normalized)
        ledger["stage changes"] += pairs
        print(
            "Dynamic stages:",
            pairs,
            "supports,",
            changes,
            "changes and",
            equality,
            "exact thresholds",
        )
    pairs, sizes = multi_tape_test()
    ledger["four tapes"] += pairs
    print("Four tapes sharing one basis:", pairs, "support tests. Paused runs:", sizes)
    for grouped in (True, False):
        pairs, revisited, guards = repeated_tests(grouped)
        ledger["translated"] += pairs
        print(
            "Three translated frames:",
            pairs,
            "support tests,",
            revisited,
            "old winners,",
            guards,
            "local guards",
        )
    for normalized in (False, True):
        pairs, excess, kinds = bundle_tests(normalized)
        ledger["marked norms"] += pairs
        print(
            "Angle comparison:", pairs, "support tests,", excess, "strict future excesses.", kinds
        )
    for normalized in (False, True):
        pairs, changes = nested_mark_test(normalized)
        ledger["nested"] += pairs
        print("Nested projections:", pairs, "support tests,", changes, "changes")
    pp, repeats, guards = repeated_tests(True, True)
    ledger["translated"] += pp
    print("Translated norm terms:", pp, "support tests,", repeats, "old winners,", guards, "guards")
    for seed, expected_checks, future, changed in (
        (360, 245_280, 15_391, 49),
        (1209, 245_760, 16_701, 51),
    ):
        pq, stats = quantile_tests(seed)
        check(
            stats[:6] == (360, 154, 246_400, expected_checks, future, changed)
            and stats[7:] == (8, 12, 4),
            ("quantile counts", seed, stats),
        )
        ledger["quantiles"] += pq
        print(
            "Winner-only replay",
            seed,
            pq,
            "directions/eligible centers/nominal slots/base-law checks/future checks/"
            "reinsertions/removals/advances/equalities/distant",
            stats,
        )
        print(
            "Completed tie: both positive rows give 1/8, row 0 wins, "
            "row 1 interpolates and fails at completed tie rule slope."
        )
    pairs, stats = mixed_shift_test()
    check(stats == (77, 36864, 932, 1452), ("joint shift counts", stats))
    ledger["joint shifts"] += pairs
    print("Mixed graph and pair schedules", pairs, stats)
    print("Age thresholds frozen:", frozen_directions())
    for seed, future, restored, floors, negative in (
        (360, 40_687, [8, 6], 130, 122),
        (1209, 41_973, [14, 2], 139, 126),
    ):
        pairs, stats = test_orthogonal(seed)
        check(
            stats[:6] == (664, future, 15, restored, floors, negative),
            ("orthogonal counts", seed, stats),
        )
        ledger["orthogonal"] += pairs
        print(
            "Orthogonal steps and intercepts",
            seed,
            pairs,
            "directions/future checks/projections/restored/strict floors/negative/"
            "reinsertions/honest replays/corrupt replays",
            stats,
        )
    pairs, stats = sliced_game()
    check(stats[1] == 40_522 and stats[-3:] == (216, 24, 6), ("scaled counts", stats))
    ledger["scaled"] += pairs
    print("Scaled rational example", pairs, "same statistics plus small/large/equalities", stats)
    contractions, profiles = slice_checks(), slice_profiles()
    check(contractions == (24, 1347) and profiles == 144, ("slice counts", contractions, profiles))
    print("Cap contractions", contractions, "slice profiles", profiles)
    # Ordered-pair counts by construction. The other checks are separate.
    expected = {
        "basic": 3_013,
        "walls": 118_691,
        "geometric": 62_658,
        "normalized": 102_152,
        "earlier supports": 50,
        "branching": 87_723,
        "coded rows": 5_675,
        "marking": 400,
        "local": 89_042,
        "smooth": 8_192,
        "row schedules": 69_984,
        "stage changes": 6_498,
        "four tapes": 25_921,
        "translated": 13_068,
        "marked norms": 109_589,
        "nested": 3_362,
        "quantiles": 58_482,
        "joint shifts": 1_401_856,
        "orthogonal": 132_098,
        "scaled": 69_169,
    }
    check(dict(ledger) == expected, ("ordered support counts by group", ledger))
    total_pairs = sum(ledger.values())
    check(total_pairs == 2_367_623, ("ordered support ledger", total_pairs))
    print("PASS.", total_pairs, "ordered support checks. Exact finite instances only.")
