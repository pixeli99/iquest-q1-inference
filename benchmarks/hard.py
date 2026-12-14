"""Multi-stage discrete mathematics with independently computed answer keys."""
import math as M
import random
from fractions import Fraction
from itertools import product
from collections import Counter


def advanced(seed=367, rounds=6):
    rng = random.Random(seed)
    qs = []
    for _ in range(rounds):

        def add(q, v):
            assert type(v) is int
            qs.append((q, v))

        def frac(q, f):
            add(
                q + " Express the probability as u/v in lowest terms and find u+v.",
                f.numerator + f.denominator,
            )

        a, b, c = sorted(rng.sample(range(2, 11), 3))
        p, q = sorted(rng.sample([7, 11, 13, 17, 19, 23, 29, 31, 37], 2))
        n = rng.randint(39, 120)
        m = rng.randint(5, 12)
        w = rng.randint(12, 30)
        add(
            f"Find the sum of the least nonnegative residues of k^2 modulo {p}, as k ranges from 1 to {n}.",
            sum(k * k % p for k in range(1, n + 1)),
        )
        add(
            f"How many positive integers x no larger than {n*n} have gcd(x,{a*b*c}) exactly equal to {b}?",
            sum(M.gcd(i, a * b * c) == b for i in range(1, n * n + 1)),
        )
        add(
            f"Compute the sum of floor({p}k/{q}) over integers k from 1 to {n}, inclusive.",
            sum(p * i // q for i in range(1, n + 1)),
        )
        add(
            f"Let x and y be the two roots of t^2-{b}t+{c}=0. Find the remainder when x^{m}+y^{m} is divided by {p}.",
            powers(b, c, m) % p,
        )
        add(
            f"Find the last three digits of {n}^{p**q} interpreted as an integer.",
            pow(n, p**q, 1000),
        )
        add(
            f"From the set of numbers 1 through {n} choose two distinct values. How many unordered choices have sum divisible by {m} and product even?",
            sum((i + j) % m == 0 and i * j % 2 == 0 for i in range(1, n + 1) for j in range(1, i)),
        )
        d = M.gcd(n, m) + M.gcd(p, q) + M.gcd(n - p, m - q)
        add(
            f"How many lattice points are strictly inside the triangle with vertices (0,0), ({n},{m}), ({p},{q})?",
            (abs(n * q - m * p) - d + 2) // 2,
        )
        add(
            f"A box has {a} red, {b} green and {c} blue marbles. How many ways are there to select a set of {m} individual marbles containing all three colors?",
            sum(
                M.comb(a, i) * M.comb(b, j) * M.comb(c, m - i - j)
                for i in range(1, a + 1)
                for j in range(1, b + 1)
                if m - i - j >= 1
            ),
        )
        freq = Counter(sum(e) for e in product(range(1, m + 1), repeat=3))
        frac(
            f"Three independent fair dice each have the numbers 1 to {m}. Given their sum is odd, what is the probability that it is divisible by 3?",
            Fraction(
                sum(cnt for x, cnt in freq.items() if x % 6 == 3),
                sum(cnt for x, cnt in freq.items() if x % 2),
            ),
        )
        add(
            f"How many solutions in positive integers (x,y,z) satisfy {a}x+{b}y+{c}z={n}?",
            sum(
                k > 0 and k % c == 0
                for i in range(1, n // a + 1)
                for j in range(1, n // b + 1)
                for k in [n - a * i - b * j]
            ),
        )
        add(
            f"Write every integer from 1 to {n*w} in base ten. How many times is the digit {a} used?",
            sum(str(i).count(str(a)) for i in range(1, n * w + 1)),
        )
        add(
            f"Find the coefficient of x^{m} in (1 + x + x^2)^{w}.",
            sum(M.comb(w, i) * M.comb(w - i, m - 2 * i) for i in range(m // 2 + 1)),
        )
        add(
            f"How many numbers from 1 through {n*w} inclusive are divisible by at least two distinct members of the set {{{a}, {b}, {c}}}?",
            sum(sum(i % t == 0 for t in (a, b, c)) >= 2 for i in range(1, n * w + 1)),
        )
        add(
            f"A binary string contains exactly {m} zeros and {w} ones. How many such strings have no two consecutive zeros? Give the remainder modulo {q}.",
            M.comb(w + 1, m) % q,
        )
        add(
            f"The polynomial f has degree at most two, and f(0)={a}, f(1)={b}, f(2)={c}. Evaluate f({w}).",
            a + (b - a) * w + (a - 2 * b + c) * M.comb(w, 2),
        )
        add(
            f"Let A=2^{a} times 3^{b} times 5^{c}. How many positive divisors of A are squares but not cubes?",
            M.prod(t // 2 + 1 for t in (a, b, c)) - M.prod(t // 6 + 1 for t in (a, b, c)),
        )
    rng.shuffle(qs)
    return qs


def powers(s, t, k):
    a, b = 2, s
    for _ in range(1, k):
        a, b = b, s * b - t * a
    return b
