"""Check development labels against small exhaustive problems."""
from itertools import product, combinations, permutations
import unittest

from benchmarks.challenge import bridges, necklaces, onto, fixed_points, challenge


class Labels(unittest.TestCase):
    def test_bridge(self):
        from itertools import accumulate

        for n in range(2, 7):
            peak = [
                max(y)
                for x in product((-1, 1), repeat=2 * n)
                for y in [list(accumulate(x))]
                if y[-1] == 0 and min(y) >= 0
            ]
            for h in range(1, n + 1):
                self.assertEqual(bridges(n, h), sum(v >= h for v in peak))

    def test_orbits(self):
        for n in range(2, 10):
            for k in range(n + 1):
                orbits = set()
                for ids in combinations(range(n), k):
                    w = tuple(i in ids for i in range(n))
                    orbits.add(min(w[j:] + w[:j] for j in range(n)))
                self.assertEqual(necklaces(n, k), len(orbits))

    def test_assignment(self):
        for n in range(1, 8):
            counts = [0] * (n + 1)
            for p in permutations(range(n)):
                counts[sum(j == i for i, j in enumerate(p))] += 1
            self.assertEqual(counts, [fixed_points(n, k) for k in range(n + 1)])
            for k in range(1, min(n + 1, 5)):
                ref = sum(len(set(x)) == k for x in product(range(k), repeat=n))
                self.assertEqual(onto(n, k), ref)

    def test_coin(self):
        from math import comb

        for n in range(7, 12):
            ref = sum(x.find("HH") == n - 2 for y in product("HT", repeat=n) for x in ["".join(y)])
            self.assertEqual(ref, sum(comb(n - 2 - i, i) for i in range((n - 2) // 2 + 1)))
        self.assertEqual(len(challenge(3571, 8)), 96)


if __name__ == "__main__":
    unittest.main()
