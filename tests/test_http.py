"""CPU-only protocol tests for the submission's HTTP transport."""
import http.client
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import unittest
from starter.server import Server


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.s = Server(("127.0.0.1", 0))
        self.thread = threading.Thread(target=self.s.serve_forever, kwargs={"poll_interval": 0.02})
        self.thread.start()

    def tearDown(self):
        self.s.shutdown()
        self.s.server_close()
        self.thread.join()

    def send(self, body=None, key=None):
        conn = http.client.HTTPConnection(*self.s.server_address, timeout=4)
        headers = {} if key is None else {"Authorization": "Bearer " + key}
        try:
            if body is None:
                conn.request("GET", "/health", headers=headers)
            else:
                conn.request("POST", "/v1/completions", json.dumps(body), headers)
            r = conn.getresponse()
            data = r.read()
            return r.status, r.getheader("X-Worker-Idle"), data
        finally:
            conn.close()

    def test_auth_and_readiness(self):
        self.assertEqual(self.send()[0], 503)
        self.s.ready = True
        self.assertEqual(self.send()[:2], (200, "1"))
        self.s.api_key = "test-only"
        for body in [None, {"prompt": "mock", "max_tokens": 2}]:
            for key in [None, "wrong"]:
                self.assertEqual(self.send(body, key)[0], 401)
        self.assertEqual(self.send(None, "test-only")[0], 200)

    def test_validation(self):
        self.s.ready = True
        for body in [
            [],
            {"prompt": 1},
            {"prompt": "ok", "max_tokens": False},
            {"prompt": "ok", "max_tokens": 0},
            {"prompt": "ok", "max_tokens": 65536},
        ]:
            self.assertEqual(self.send(body)[0], 400)
        self.assertTrue(self.s.pending.empty())

    def test_separate_inflight(self):
        self.s.ready = True
        with ThreadPoolExecutor(2) as pool:
            fut = [
                pool.submit(self.send, dict(prompt=p, max_tokens=n))
                for p, n in [("x", 8), ("y", 32768)]
            ]
            batch = [self.s.pending.get(timeout=2) for _ in range(2)]
            try:
                self.assertEqual(self.send()[:2], (200, "0"))
                self.assertEqual(sorted((p, n) for p, n, _ in batch), [("x", 8), ("y", 32768)])
            finally:
                for p, _, f in reversed(batch):
                    f.set_result("transport-test-" + p)
            vals = [json.loads(f.result()[2]) for f in fut]
            self.assertEqual(vals, [{"choices": [{"text": "transport-test-" + p}]} for p in "xy"])
        self.assertEqual(self.send()[:2], (200, "1"))


if __name__ == "__main__":
    unittest.main()
