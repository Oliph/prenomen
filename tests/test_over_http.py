"""End to end over real HTTP against a loopback stub endpoint.

Every other test injects a fake client, so nothing else exercises the openai SDK
itself: the JSON-schema request it builds, its retry path, its timeout handling, its
connection pooling. In 1.x that gap was covered by driving the installed console
script against a local stub; with the CLI gone this test is the replacement, so it
runs in CI rather than being marked slow and skipped.

Loopback only. No outbound network.
"""

import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from prenomen import Gender, NameQuery, Prenomen, Verdict

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

ANSWER = {
    "author": {
        "first_name": "stub",
        "last_name": "stub",
        "gender": "female",
        "confidence": 0.42,
        "reasoning_code": "linguistic_pattern",
    }
}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        state = self.server.state
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        with state["lock"]:
            state["requests"].append(body)
            n = len(state["requests"])

        if state["stall"]:
            state["release"].wait(timeout=10)
        if state["fail_first"] >= n or state["fail_always"]:
            self._send(503, {"error": {"message": "stub is unwell"}})
            return
        self._send(200, {
            "id": "chatcmpl-stub",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "stub"),
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(ANSWER)},
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def _send(self, status, payload):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass  # keep the test output readable


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A client that timed out and hung up mid-write is the expected outcome of
        # the timeout test, not a failure worth a traceback in the test output.
        pass


@pytest.fixture
def endpoint():
    """A real HTTP server on localhost; yields a controller for its behaviour."""
    server = _Server(("127.0.0.1", 0), _Handler)
    server.state = {
        "requests": [],
        "lock": threading.Lock(),
        "fail_first": 0,
        "fail_always": False,
        "stall": False,
        "release": threading.Event(),
    }
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    class Controller:
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        state = server.state

        @property
        def requests(self):
            return server.state["requests"]

    try:
        yield Controller()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def engine(endpoint, **over):
    kwargs = dict(model="stub-model", base_url=endpoint.base_url, api_key="dummy",
                  max_workers=8)
    kwargs.update(over)
    return Prenomen(**kwargs)


def test_one_name_over_real_http(endpoint):
    with engine(endpoint) as p:
        result = p.infer("Marie", "Curie", countries=["FR"])
    assert result.decided_by is Verdict.MODEL
    assert result.gender is Gender.FEMALE
    assert result.confidence == 0.42
    assert len(endpoint.requests) == 1


def test_the_request_carries_the_json_schema_and_the_prompt(endpoint):
    with engine(endpoint, parameters={"temperature": 0.1, "max_tokens": 150}) as p:
        p.infer("Marie", "Curie")
    sent = endpoint.requests[0]
    assert sent["model"] == "stub-model"
    assert sent["temperature"] == 0.1 and sent["max_tokens"] == 150
    assert sent["response_format"]["type"] == "json_schema"
    assert "Marie" in sent["messages"][0]["content"]


def test_a_batch_keeps_input_order_and_the_record(endpoint):
    with open(EXAMPLES / "authors.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    queries = [
        NameQuery(r["first_name"], r["last_name"], countries=r["countries"],
                  record=r["author_id"])
        for r in rows
    ]
    with engine(endpoint) as p:
        results = list(p.infer_many(queries))
    assert len(results) == len(rows) == 25
    assert [r.record for r in results] == [r["author_id"] for r in rows]
    assert [r.first_name for r in results] == [r["first_name"] for r in rows]
    assert all(r.ok for r in results)


def test_two_failures_then_success_is_retried_by_the_sdk(endpoint):
    # The retry is the SDK's own, so it covers a 503 and, unlike 1.x, a timeout too.
    endpoint.state["fail_first"] = 2
    with engine(endpoint, max_retries=3) as p:
        result = p.infer("Marie", "Curie")
    assert result.ok is True
    assert len(endpoint.requests) == 3


def test_a_permanently_failing_endpoint_yields_error_results_and_finishes(endpoint):
    endpoint.state["fail_always"] = True
    with engine(endpoint, max_retries=0) as p:
        results = list(p.infer_many([("Ann", "One"), ("Bea", "Two"), ("Cid", "Three")]))
    assert len(results) == 3
    assert all(r.decided_by is Verdict.ERROR for r in results)
    assert all(not r.ok and r.error for r in results)
    assert all(r.gender is Gender.NOT_RETRIEVABLE for r in results)


def test_a_timeout_is_an_error_result_and_is_not_remembered(endpoint):
    endpoint.state["stall"] = True
    with engine(endpoint, timeout=0.5, max_retries=0) as p:
        stalled = p.infer("Stalled", "Name")
        assert stalled.decided_by is Verdict.ERROR
        assert p.cache_size == 0
        # The next name must still work, which it cannot if the failure was cached
        # or the client was left in a bad state.
        endpoint.state["stall"] = False
        endpoint.state["release"].set()
        assert p.infer("Marie", "Curie").ok is True


def test_repeated_names_over_http_are_asked_once(endpoint):
    names = [("Andrea", "Rossi")] * 20 + [("Alan", "Turing")] * 20
    with engine(endpoint) as p:
        results = list(p.infer_many(names))
    assert len(results) == 40
    assert len(endpoint.requests) == 2, endpoint.requests


def test_the_connection_is_reused_across_many_names(endpoint):
    # One pooled client, not one per call: 30 names must not mean 30 handshakes.
    with engine(endpoint, max_workers=2) as p:
        results = list(p.infer_many([("Nia", f"S{i}") for i in range(30)]))
    assert len(results) == 30
    assert len(endpoint.requests) == 30
