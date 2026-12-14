"""Separate math families for checking generalization. Kept outside the service."""
import itertools
import math
import random
from fractions import Fraction


def holdout(seed=187312, rounds=4):
    rng = random.Random(seed)
    results = []
    for _ in range(rounds):

        def add(q, n):
            assert type(n) is int
            results.append((q, n))

        def frac(q, p):
            add(q + " If the result in lowest terms is a/b, find a+b.", p.numerator + p.denominator)

        x, y, z = rng.sample(range(10, 96), 3)
        m, n, k = rng.sample(range(3, 10), 3)
        a, b, c = sorted(rng.sample(range(1, 15), 3))
        p, q = rng.sample([7, 11, 13, 17, 19], 2)
        add(
            f"An integer has remainder {x%p} modulo {p} and remainder {y%q} modulo {q}. What is the smallest positive such integer?",
            next(i for i in range(1, p * q + 1) if i % p == x % p and i % q == y % q),
        )
        add(
            f"Let B = {m}^3 + {n}^2. What is the smallest integer to be added to B to obtain a perfect square?",
            (math.isqrt(m**3 + n**2 - 1) + 1) ** 2 - m**3 - n**2,
        )
        add(
            f"A line has slope {m} and contains ({x}, {y}). What is the y coordinate of the point on this line with x coordinate {z}?",
            y + m * (z - x),
        )
        add(
            f"The geometric sequence with initial term {x} and common ratio {m} has {k} terms. Calculate its sum.",
            x * (m**k - 1) // (m - 1),
        )
        add(
            f"For a polynomial P of degree three with roots {a}, {b} and {c}, its leading coefficient is {m}. Compute P({n}).",
            m * (n - a) * (n - b) * (n - c),
        )
        add(
            f"The first two terms of an arithmetic progression are {x} and {x+m}. If the terms in positions {a} to {c}, inclusive, are added, what is the result?",
            sum(x + (i - 1) * m for i in range(a, c + 1)),
        )
        add(
            f"In a family the mother's age is {m} times her child's age. In {n*(m-2)} years the mother will be twice her child's age. How old is the mother now?",
            m * n,
        )
        add(
            f"A bicycle travels {x*m} kilometers at {x} km/h, rests for {n} hours, then travels {y*k} kilometers at {y} km/h. Find the total time including rest, in hours.",
            m + n + k,
        )
        add(
            f"A number is chosen from the integers 1 through {x*y}. How many choices give remainder {m%k} when divided by {k}?",
            sum(i % k == m % k for i in range(1, x * y + 1)),
        )
        add(
            f"A rectangular garden measures {x} by {y} meters. A uniform walkway of width {m} meters is built outside all four sides and includes the corners. What is the walkway's area?",
            (x + 2 * m) * (y + 2 * m) - x * y,
        )
        add(f"The diagonals of a rhombus are {2*x} and {y}. What is its area?", x * y)
        add(
            f"Three spheres of radii {a}, {b}, and {c} are melted together to make a single sphere. If its radius is r, find r cubed.",
            a**3 + b**3 + c**3,
        )
        add(
            f"A convex polygon has {m+n+k} sides. What is the sum of its interior angles in degrees?",
            180 * (m + n + k - 2),
        )
        add(
            f"How many triples of nonnegative integers (u,v,w) satisfy u+2v+3w={x}?",
            sum(2 * v + 3 * w <= x for v in range(x + 1) for w in range(x + 1)),
        )
        add(
            f"How many strings of length {n+4} made of A and B contain exactly {m if m<n+4 else n} occurrences of A?",
            math.comb(n + 4, m if m < n + 4 else n),
        )
        add(
            f"How many permutations of the integers from 1 to {m} have 1 and 2 adjacent?",
            2 * math.factorial(m - 1),
        )
        add(
            f"A path from (0,0) to ({m},{n}) uses only unit moves east or north. How many paths avoid the point (1,2)?",
            math.comb(m + n, m) - 3 * math.comb(m + n - 3, m - 1),
        )
        add(
            f"How many ordered pairs of integers (a,b) satisfy a^2+b^2={x*x+y*y}?",
            sum(
                1 if x * x + y * y - i * i == 0 else 2
                for i in range(-x - y, x + y + 1)
                if x * x + y * y >= i * i
                and math.isqrt(x * x + y * y - i * i) ** 2 == x * x + y * y - i * i
            ),
        )
        frac(
            f"A fair coin is tossed {m+n} times. What is the probability of exactly {m} heads?",
            Fraction(math.comb(m + n, m), 2 ** (m + n)),
        )
        frac(
            f"Two fair {n}-sided dice numbered from 1 to {n} are rolled. What is the probability that their sum is strictly greater than {n}?",
            Fraction(n + 1, 2 * n),
        )
        frac(
            f"One randomly selects a number from 1 through {x} and independently one from 1 through {y}. Find the probability their product is odd.",
            Fraction(((x + 1) // 2) * ((y + 1) // 2), x * y),
        )
        add(
            f"Write {x*y} in base {m}. What is the sum of the digits? Give the answer in base ten.",
            digit_sum(x * y, m),
        )
        add(
            f"What is the smallest prime number larger than {x*y}?",
            next(
                t
                for t in range(x * y + 1, 2 * x * y)
                if all(t % f for f in range(2, math.isqrt(t) + 1))
            ),
        )
        add(f"Compute {x} squared minus {y} squared.", x * x - y * y)
    rng.shuffle(results)
    return results


def digit_sum(v, b):
    return 0 if not v else v % b + digit_sum(v // b, b)
