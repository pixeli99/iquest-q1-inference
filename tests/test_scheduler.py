"""CPU check of reply ownership, idle heartbeats and queue coalescing."""
import queue
import unittest
from concurrent.futures import Future

from starter.scheduler import collect, publish


class TestScheduler(unittest.TestCase):
    def test_refill(self):
        pending = queue.Queue()
        wait = {}
        empty = lambda: collect(pending, wait, 0, False)
        self.assertEqual(empty(), {})
        a, b, c = [Future() for _ in range(3)]
        pending.put(("p", 13, a))
        pending.put(("q", 17, b))
        pending.put(("r", 21, c))
        self.assertEqual(empty(), {0: ("p", 13), 1: ("q", 17)})
        self.assertEqual(empty(), {})
        publish(wait, {1: "ok"})
        self.assertEqual(b.result(), "ok")
        self.assertEqual(collect(pending, wait, 0, True), {1: ("r", 21)})
        self.assertEqual(wait, {0: a, 1: c})
        publish(wait, {0: ValueError("bad"), 1: "valid"})
        self.assertRaises(ValueError, a.result)
        self.assertEqual(c.result(), "valid")
        self.assertEqual(wait, {})


if __name__ == "__main__":
    unittest.main()
