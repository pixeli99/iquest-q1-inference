"""No GPUs or service needed. Exercise both success and failure paths."""

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from threading import Event, Lock
import unittest
from unittest.mock import patch

from benchmarks.data import suites
from benchmarks.run import send, prompt, extract, measure


class Workload(unittest.TestCase):
    def test_groups(self):
        sets = suites()
        self.assertEqual([len(group) for group in sets.values()], [140, 240, 150, 180])
        self.assertEqual(len({q for group in sets.values() for _, q, _ in group}), 710)
        for group in sets.values():
            self.assertTrue(all(type(label) is int for _, _, label in group))

    def test_box(self):
        self.assertEqual(extract(r"\boxed{42} then \boxed{ -13 }."), -13)
        self.assertEqual(extract(r"\boxed{+0007}"), 7)
        for part in ("", "1,000", "2.0", "2+3", "1 kg", "１２", "{1}", "4" * 2049):
            self.assertIsNone(extract(r"\boxed{5} and \boxed{" + part + "}"))
        self.assertIsNone(extract(r"\boxed{1} \boxed{99"))
        self.assertIsNone(extract("87"))

    def test_refill(self):
        rows = [(0, str(i), i) for i in range(6)]
        active, seen = set(), set()
        lock, can_finish = Lock(), Event()

        def request(q, budget):
            self.assertEqual(budget, 32768)
            with lock:
                self.assertNotIn(q, seen)
                seen.add(q)
                active.add(q)
                self.assertLessEqual(len(active), 2)
            if q == "0":
                self.assertTrue(can_finish.wait(5))
            if q == "3":
                can_finish.set()
            with lock:
                active.remove(q)
            return 11, r"\boxed{" + q + "}"

        summary = measure(rows, request)
        self.assertEqual(summary["correct"], 6)
        self.assertEqual(len(seen), 6)
        self.assertFalse(active)
        self.assertEqual(summary["p95_ms"], 11)

    def test_failure(self):
        rows = [(0, "a", 5), (1, "b", 0)]
        invalid = measure(rows, lambda q, n: (4, "no answer"))
        self.assertEqual(invalid["valid"], 0)
        self.assertEqual(invalid["correct"], 0)
        with self.assertRaises(ValueError):
            measure([])
        with self.assertRaises(TimeoutError):
            measure(rows, lambda q, n: (_ for _ in ()).throw(TimeoutError()))

    def test_loopback(self):
        requests = []

        class Model(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, payload, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"text": r"\boxed{4}"}]}).encode())

        with HTTPServer(("127.0.0.1", 0), Model) as server, ThreadPoolExecutor(1) as pool:
            server.timeout = 5
            listener = pool.submit(server.handle_request)
            with patch.dict(os.environ, {"API_KEY": "placeholder"}):
                _, text = send("Two plus two?", 35, port=server.server_port)
            listener.result(timeout=5)
        self.assertEqual(extract(text), 4)
        self.assertEqual(
            requests,
            [
                (
                    "/v1/completions",
                    {"model": "IQuest-Q1", "max_tokens": 35, "prompt": prompt("Two plus two?")},
                    "Bearer placeholder",
                )
            ],
        )
        self.assertEqual(
            prompt("x"),
            "<|iquest_user|>x\n\nPut your final answer as a single integer "
            "in \\boxed{}.<|iquest_end|><|iquest_assistant|><think>",
        )
