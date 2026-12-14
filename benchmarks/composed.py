"""Fifteen independent families of short puzzles with exact labels."""
from fractions import Fraction
from math import comb, gcd
from random import Random
from .counting import per, fence, necklaces, basepal, cycles, csum, interior, coeff, frac


def generate(seed=492615, n=12, skip=(), tagged=False):
    rng = Random(seed)
    if not 1 <= n <= 24:
        raise ValueError("puzzle count")
    ri = rng.randint
    seen = set(skip)
    out = []
    for _ in range(n):
        used = set()
        for attempt in range(1400):
            if len(used) == 15:
                break

            def add(t, prompt, value):
                if t in used or prompt in seen:
                    return
                assert type(value) == int
                used.add(t)
                out.append((t if tagged else t // 3, prompt, value))
                seen.add(prompt)

            i, j = ri(7, 13), ri(3, 6)
            add(
                0,
                f"Using an alphabet of {j} letters, how many length-{i} strings have unequal neighboring letters and contain each of the {j} letters at least once?",
                per(i, j),
            )
            z, b = ri(8, 16), ri(2, 4)
            if z >= 2 * b:
                add(
                    1,
                    f"A walk on the integers starts at 0 and takes {2*z} steps of +1 or -1, finishing at 0. Its minimum position is exactly -{b} and its maximum is exactly {b}. How many walks are possible?",
                    fence(2 * z, b),
                )
            m, h = ri(9, 23), ri(3, 8)
            add(
                2,
                f"Place {h} red beads and {m-h} blue beads in a circle. The beads of each color are alike. Two arrangements are the same if a rotation takes one to the other. Reflections do not identify arrangements unless also obtainable by rotation. How many arrangements are there?",
                necklaces(m, h),
            )
            a, b, c = ri(2, 12), ri(2, 9), ri(5, 24)
            d = ri(301, 1001)
            add(
                3,
                rf"Find the least nonnegative residue of \({a}^{{{b}^{{{c}}}}}+{b}^{{{c}^{{{a}}}}}\) modulo {d}.",
                (pow(a, b**c, d) + pow(b, c**a, d)) % d,
            )
            s, r, u, v = ri(401, 1234), ri(7, 16), ri(1, 6), ri(12, 48)
            add(
                4,
                rf"How many integers \(x\) from 1 through {s} satisfy \(x\equiv {u}\pmod{{{r}}}\) and \(\gcd(x,{v})=1\)?",
                sum(gcd(x, v) == 1 for x in range(u, s + 1, r)),
            )
            x, y = ri(5, 12), ri(5, 29)
            add(
                5,
                f"How many positive integers divisible by {y} have a palindromic base-{x} expansion of exactly six digits? Leading zeros are excluded.",
                basepal(x, y),
            )
            total, m, gap = ri(21, 42), ri(14, 29), ri(2, 4)
            count = sum(
                i + gap <= j and j + gap <= total - i - j <= m
                for i in range(1, m)
                for j in range(1, m)
            )
            add(
                6,
                rf"How many triples of positive integers \((a,b,c)\) satisfy \(a+b+c={total}\), \(b-a\ge {gap}\), \(c-b\ge {gap}\) and \(c\le {m}\)?",
                count,
            )
            x, d, k = ri(8, 16), ri(3, 6), ri(2, 5)
            add(
                7,
                f"Consider permutations of the integers from 1 through {x}. How many have no cycle of length smaller than {d}, including fixed points as cycles of length 1?",
                cycles(x, d),
            )
            a, b = sorted(rng.sample(range(1, 9), 2))
            p = Fraction(a, b)
            expectation = sum((1 / p) ** j for j in range(1, k + 1))
            add(
                8,
                rf"Each independent toss of a biased coin has probability \({p.numerator}/{p.denominator}\) of heads. Stop at the first occurrence of {k} consecutive heads. Write the mean number of tosses through stopping as \(A/B\) in lowest terms. Find \(A+B\).",
                frac(expectation),
            )
            p, q = ri(9, 24), ri(1, 8)
            u, v = ri(1, 7), ri(11, 27)
            add(
                9,
                rf"How many lattice points lie strictly inside the triangle with vertices \((0,0),({p},{q}),({u},{v})\)?",
                interior(p, q, u, v),
            )
            a, b, c = ri(2, 8), ri(2, 9), ri(1, 9)
            k = ri(6, 10)
            add(
                10,
                rf"The complex roots of \(x^3-{a}x^2+{b}x-{c}=0\), with multiplicity, are \(p,q,r\). Find \(p^{{{k}}}+q^{{{k}}}+r^{{{k}}}\).",
                csum(a, b, c, k),
            )
            a, b, c, h = ri(5, 23), ri(3, 19), ri(6, 23), ri(45, 117)
            add(
                11,
                rf"Evaluate the sum \(\sum_{{j=1}}^{{{h}}}\left\lfloor\frac{{{a}j+{b}}}{{{c}}}\right\rfloor\).",
                sum((a * z + b) // c for z in range(1, h + 1)),
            )
            k, a, b, r = ri(5, 10), ri(2, 6), ri(1, 4), ri(6, 12)
            add(
                12,
                rf"What is the coefficient of \(x^{{{r}}}\) in \((1+{a}x+{b}x^3)^{{{k}}}\)?",
                coeff(k, a, b, r),
            )
            k = ri(12, 35)
            a, b = sorted(rng.sample(range(2, 8), 2))
            y = sum((j % a == 0) != (j % b == 0) for j in range(1, k * k + 1))
            add(
                13,
                f"From 1 through {k**2}, how many positive integers are divisible by exactly one of {a} and {b} and are not perfect squares?",
                y - sum((i * i % a == 0) != (i * i % b == 0) for i in range(1, k + 1)),
            )
            n1, n2, n3 = ri(4, 11), ri(3, 9), ri(4, 12)
            size = ri(4, 8)
            yes = sum(
                comb(n1, i) * comb(n2, j) * comb(n3, size - i - j)
                for i in range(1, size)
                for j in range(1, size - i)
                if i > j
            )
            f = Fraction(yes, comb(n1 + n2 + n3, size))
            add(
                14,
                rf"A bag holds {n1} white, {n2} black and {n3} green balls. Draw {size} uniformly without replacement. The probability of seeing all three colors and more white balls than black is \(A/B\) in lowest terms. Find \(A+B\).",
                frac(f),
            )
        assert len(used) == 15, used
    rng.shuffle(out)
    return out
