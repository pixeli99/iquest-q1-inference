"""Recover problem parameters from the rendered self-tests and check all labels."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import factorial, gcd, isqrt, lcm
import re
import unittest
from benchmarks.composed import generate


def rational(x):
    return x.numerator + x.denominator


def verify(k, p):
    val = tuple(map(int, re.findall(r"\d+", p)))
    if k == 0:
        m, n, last = val
        assert m == last
        # Number of distinct letters seen, previous position already chosen.
        ways = Counter({1: m})
        for _ in range(n - 1):
            nxt = Counter()
            for t, c in ways.items():
                nxt[t] += c * (t - 1)
                if t < m:
                    nxt[t + 1] += c * (m - t)
            ways = nxt
        return ways[m]
    if k == 1:
        _, n, _, _, _, b, c = val
        assert b == c
        ways = Counter({(0, False, False): 1})
        for _ in range(n):
            nxt = Counter()
            for (x, h, l), z in ways.items():
                for y in (x - 1, x + 1):
                    if abs(y) <= b:
                        nxt[y, h or y == b, l or y == -b] += z
            ways = nxt
        return ways[0, True, True]
    if k == 2:
        red, blue = val

        # Rotate the gaps between successive red beads. Orbit sizes
        # have divisors of gcd(red,blue).
        def circular(r, b):
            ways = factorial(r + b) // factorial(r) // factorial(b)
            reps = [t for t in range(2, gcd(r, b) + 1) if not (r % t or b % t)]
            short = [(t, circular(r // t, b // t)) for t in reps]
            full = ways - sum(c[0] * ((r + b) // t) for t, c in short)
            assert full % (r + b) == 0
            a = full // (r + b)
            return a, a + sum(c[0] for _, c in short)

        return circular(red, blue)[1]
    if k == 3:
        a, b, c, d, e, f, m = val

        def tower(x, y, z):
            t = x
            for _ in range(z):
                v = 1
                for _ in range(y):
                    v = v * t % m
                t = v
            return t

        return (tower(a, b, c) + tower(d, e, f)) % m
    if k == 4:
        _, s, u, r, v, _ = val
        return sum(x % r == u and gcd(v, x) == 1 for x in range(1, s + 1))
    if k == 5:
        d, r = val
        hits = 0
        for a in range(r * r, r**3):
            b = a
            for _ in range(3):
                a, z = divmod(a, r)
                b = b * r + z
            hits += b % d == 0
        return hits
    if k == 6:
        n, a, b, m = val
        return sum(
            x + y + z == n and y >= x + a and z >= y + b
            for x, y, z in combinations(range(1, m + 1), 3)
        )
    if k == 7:
        _, n, d, _ = val

        # Partition the size into cycle lengths and divide permutations
        # by all equivalent cycle rotations and reorderings.
        def parts(total, length, den):
            if total == 0:
                return factorial(n) // den
            if length > total:
                return 0
            return sum(
                parts(total - i * length, length + 1, den * length**i * factorial(i))
                for i in range(total // length + 1)
            )

        return parts(n, d, 1)
    if k == 8:
        h, t, m = val
        a, b = Fraction(0), Fraction(0)
        for _ in range(m):
            a, b = 1 + Fraction(h, t) * a, Fraction(t - h, t) + Fraction(h, t) * b
        return rational(a / (1 - b))
    if k == 9:
        _, _, a, b, c, d = val
        return sum(
            a * y - b * x > 0 and x * d - y * c > 0 and (c - a) * (y - b) - (d - b) * (x - a) > 0
            for x in range(a + 1)
            for y in range(d + 1)
        )
    if k == 10:
        _, a, _, b, c, _, m, _, _ = val
        t = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        for _ in range(m):
            t = [[c * z, x - b * z, y + a * z] for x, y, z in t]
        return sum(t[j][j] for j in range(3))
    if k == 11:
        _, h, a, b, c = val
        # Count the qualifying lattice points by quotient, not index.
        return sum(h - max(0, (c * j - b - 1) // a) for j in range(1, 1 + (a * h + b) // c))
    if k == 12:
        r, _, a, b, _, m = val
        pol = [1] + [0] * r
        for _ in range(m):
            pol = [
                v + (pol[t - 1] * a if t else 0) + (pol[t - 3] * b if t >= 3 else 0)
                for t, v in enumerate(pol)
            ]
        return pol[r]
    if k == 13:
        _, n, a, b = val
        c = lcm(a, b)

        def how(d):
            return n // d - sum(z * z % d == 0 for z in range(1, isqrt(n) + 1))

        return how(a) + how(b) - 2 * how(c)
    if k == 14:
        a, b, c, m = val
        q = Counter({(0, 0, 0): Fraction(1)})
        for j in range(m):
            z = Counter()
            for state, v in q.items():
                for i, cap in enumerate((a, b, c)):
                    if cap == state[i]:
                        continue
                    t = list(state)
                    t[i] += 1
                    z[tuple(t)] += v * Fraction(cap - state[i], a + b + c - j)
            q = z
        return rational(sum(v for (i, j, k), v in q.items() if i > j > 0 and k > 0))
    raise ValueError(k)


class Generated(unittest.TestCase):
    def test_labels(self):
        earlier = set()
        for n, seed in [(12, 492615), (10, 14510)]:
            data = generate(seed, n, earlier, tagged=True)
            self.assertEqual(Counter(k for k, _, _ in data), dict.fromkeys(range(15), n))
            for k, p, y in data:
                with self.subTest(group=k, prompt=p):
                    self.assertNotIn(p, earlier)
                    earlier.add(p)
                    self.assertEqual(y, verify(k, p))
        self.assertEqual(len(earlier), 330)


if __name__ == "__main__":
    unittest.main()
