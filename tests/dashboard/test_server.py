"""看板后端的解析与代理冒烟测试（FastAPI TestClient + unittest）。

运行：python3 -m unittest discover -s tests -v
"""

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fastapi.testclient import TestClient

from memt_stack.dashboard import server

SAMPLE = """\
# HELP memt_sessions gauge
# TYPE memt_sessions gauge
memt_sessions{rank="0"} 2
memt_sessions{rank="1"} 3
# TYPE memt_forward_total counter
memt_forward_total{rank="0",commits="0"} 10
memt_forward_total{rank="0",commits="1"} 5
# TYPE memt_abort_total counter
memt_abort_total{rank="0"} 1
# TYPE memt_http_lifecycle_events_total counter
memt_http_lifecycle_events_total{rank="0",event="retired"} 7
memt_http_lifecycle_events_total{rank="0",event="stream_started"} 2
# TYPE memt_latency_ms histogram
memt_latency_ms_bucket{rank="0",le="1.0"} 3
memt_latency_ms_bucket{rank="0",le="+Inf"} 5
memt_latency_ms_sum{rank="0"} 4.5
memt_latency_ms_count{rank="0"} 5
"""


class ParserTest(unittest.TestCase):
    def test_parse_prometheus_labels(self):
        samples = server.parse_prometheus(SAMPLE)
        self.assertIn(("memt_sessions", {"rank": "0"}, 2.0), samples)
        self.assertEqual(len(samples), 11)

    def test_parse_metrics_aggregates_rank(self):
        metrics = server.parse_metrics(SAMPLE)
        self.assertEqual(metrics["gauges"]["memt_sessions"], 5.0)
        self.assertEqual(metrics["counters"]["memt_forward_total{commits=0}"], 10.0)
        self.assertEqual(metrics["histograms"]["memt_latency_ms"]["count"], 5.0)
        self.assertEqual(metrics["histograms"]["memt_latency_ms"]["sum"], 4.5)

    def test_build_summary_view(self):
        metrics = server.parse_metrics(SAMPLE)
        summary = server.build_summary(metrics, {}, {}, "http://x", True, 1.0)
        self.assertEqual(summary["gauges"]["sessions"], 5.0)
        self.assertEqual(summary["counters"]["forward_total"], 15.0)
        self.assertEqual(summary["counters"]["abort_total"], 1.0)
        self.assertEqual(summary["lifecycle"]["retired"], 7.0)
        self.assertEqual(summary["lifecycle"]["stream_started"], 2.0)


class FakeUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, body, status=200, content_type="application/json"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/memt/metrics":
            self._send(SAMPLE, content_type="text/plain")
        elif self.path == "/v1/loads":
            self._send(
                json.dumps(
                    {
                        "loads": [
                            {
                                "num_running_reqs": 1,
                                "num_waiting_reqs": 2,
                                "token_usage": 0.25,
                                "num_used_tokens": 10,
                                "num_total_tokens": 40,
                            }
                        ]
                    }
                )
            )
        elif self.path == "/memt/capabilities":
            self._send(json.dumps({"epoch": "epoch-test"}))
        else:
            self._send(json.dumps({"error": "not found"}), status=404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        payload = json.loads(body or b"{}")
        self._send(json.dumps({"ok": True, "echo": payload}))


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        cls.upstream.daemon_threads = True
        threading.Thread(target=cls.upstream.serve_forever, daemon=True).start()
        cls.up_url = "http://127.0.0.1:%d" % cls.upstream.server_address[1]

        cls.store = server.Store(window_seconds=120)
        cls.up = server.Upstream(cls.up_url)
        threading.Thread(target=server.poller, args=(cls.store, cls.up, 0.05), daemon=True).start()

        app = server.create_app(
            upstream=cls.up,
            store=cls.store,
            enable_proxy=True,
            proxy_timeout=5,
        )
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.upstream.shutdown()
        cls.upstream.server_close()

    def test_summary_available(self):
        deadline = time.time() + 3
        while time.time() < deadline:
            response = self.client.get("/api/summary")
            if response.status_code == 200:
                summary = response.json()
                break
            time.sleep(0.05)
        else:
            self.fail("summary never became available")
        self.assertTrue(summary["upstream"]["ok"])
        self.assertEqual(summary["gauges"]["sessions"], 5.0)
        self.assertEqual(summary["capabilities"]["epoch"], "epoch-test")

    def test_proxy_records_timeline(self):
        response = self.client.post(
            "/generate", json={"session": "s-1", "tenant": "t-1", "prompt": "hi"}
        )
        self.assertEqual(response.status_code, 200)
        reply = response.json()
        self.assertTrue(reply["ok"])
        events = self.client.get("/api/events").json()["events"]
        hits = [e for e in events if e.get("session") == "s-1"]
        self.assertTrue(hits, events)
        event = hits[-1]
        self.assertEqual(event["tenant"], "t-1")
        self.assertEqual(event["status"], 200)
        self.assertIsNotNone(event["upstream_sent"])
        self.assertIsNotNone(event["first_byte"])
        self.assertIsNotNone(event["finished"])
        self.assertGreaterEqual(event["finished"], event["first_byte"])
        sessions = self.client.get("/api/sessions").json()["sessions"]
        self.assertIn("s-1", [s["session"] for s in sessions])


if __name__ == "__main__":
    unittest.main()
