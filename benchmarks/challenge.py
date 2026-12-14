"""Synthetic exercises from parameterized identities with integer labels."""
from fractions import Fraction
from math import comb, factorial, gcd
import random


def bridges(n, h):
    count = [1] + [0] * (n + 1)
    for _ in range(2 * n):
        count = [
            (count[i + 1] if i < h - 1 else 0) + (count[i - 1] if 0 < i < h else 0)
            for i in range(n + 2)
        ]
    return comb(2 * n, n) // (n + 1) - count[0]


def necklaces(n, k):
    total = 0
    for i in range(n):
        cycles = gcd(n, i)
        length = n // cycles
        if k % length == 0:
            total += comb(cycles, k // length)
    assert total % n == 0
    return total // n


def onto(n, k):
    return sum((-1) ** i * comb(k, i) * (k - i) ** n for i in range(k + 1))


def fixed_points(n, k):
    a, b = 1, 0
    for i in range(2, n - k + 1):
        a, b = b, (i - 1) * (a + b)
    return comb(n, k) * (a if n == k else b)


def challenge(seed=95211, rounds=8):
    r = random.Random(seed)
    tasks = []

    def add(q, answer):
        if isinstance(answer, Fraction):
            q += " If the answer equals a/b in lowest terms, with b positive, report a+b."
            answer = answer.numerator + answer.denominator
        assert type(answer) == int
        tasks.append((q, answer))

    for _ in range(rounds):
        n = r.randrange(7, 12)
        k = r.randrange(3, 6)
        h = r.randrange(2, min(n, 7))
        p = r.choice((37, 43, 53, 59, 71, 97, 101))
        t, u = r.sample(range(2, 10), 2)
        a, b, c = sorted(r.sample(range(2, 13), 3))
        legs = r.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29)])
        x, y, z = [v * t for v in legs]
        add(
            f"The sides of a triangle have lengths {y}, {x} and {z}. Its incircle touches the longest side at D. What is the product of the lengths of the two segments into which D divides that side?",
            ((z + x - y) * (z - x + y)) // 4,
        )
        add(
            f"A sphere inside a right circular cone is tangent to the base and to the lateral surface along a circle. The base radius is {x}, and the slant height is {z}. Find the radius of the sphere.",
            Fraction(x * y, x + z),
        )
        add(
            f"A path starts at height 0 and takes {2*n} steps of size +1 or -1. It must end at height 0, never go below zero, and reach height {h} at least once. How many different step sequences satisfy all three requirements?",
            bridges(n, h),
        )
        add(
            f"A necklace has {n+2} beads of which exactly {k} are amber and the rest are blue. Beads of one color are identical. Two arrangements are equivalent exactly when one can be rotated to match the other. How many necklaces can be made?",
            necklaces(n + 2, k),
        )
        add(
            f"How many permutations of 1 through {n} leave exactly {k} positions fixed?",
            fixed_points(n, k),
        )
        add(
            f"{n} distinct prizes must each be given to exactly one of {k} children. Each child must get at least one prize. Find the remainder when the number of ways to do this is divided by {p}.",
            onto(n, k) % p,
        )
        add(
            f"Let x, y, z be the three roots of T^3 - {a+b+c}T^2 + {a*b+b*c+a*c}T - {a*b*c}. Find the integer (x-y)^2 (y-z)^2 (z-x)^2.",
            ((a - b) * (b - c) * (a - c)) ** 2,
        )
        add(
            f"Real numbers u and v satisfy u+v={b} and uv=-{c}. Evaluate (u^2+v^2)^2 - (u^3+v^3)(u+v).",
            (b * b + 2 * c) ** 2 - (b**3 + 3 * b * c) * b,
        )
        add(
            f"A deck contains {n} ranks with {k} distinct cards per rank. Five cards are drawn uniformly without replacement. What is the probability that their ranks have multiplicities exactly 2, 2 and 1?",
            Fraction(comb(n, 2) * comb(k, 2) ** 2 * (n - 2) * k, comb(n * k, 5)),
        )
        add(
            f"A fair coin is tossed until two consecutive heads are seen for the first time. What is the probability that the process stops at exactly toss number {n}?",
            Fraction(sum(comb(n - 2 - i, i) for i in range((n - 2) // 2 + 1)), 2**n),
        )
        add(
            f"Count the tilings of a 2 by {2*n+k} rectangle with 1 by 2 dominoes in which exactly {k} dominoes stand vertically. A vertical domino occupies an entire column. There are no gaps or overlaps.",
            comb(n + k, k),
        )
        add(
            f"Let f be the function on nonzero real numbers given by f(s)={t}*s+{u}/s. Compute the product f({a})f({b}).",
            Fraction(t * a * a + u, a) * Fraction(t * b * b + u, b),
        )
    r.shuffle(tasks)
    return tasks
