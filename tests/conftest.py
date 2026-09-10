"""Shared stubs: an OpenAI-compatible client that never touches the network.

Inherited from the 1.x end-to-end tests, where it was the most reusable thing in the
suite. It records every prompt it is sent, so a test can assert the model was never
asked, and can be told to fail, stall, or return nothing for chosen names.
"""

import threading
import time

import pytest

from prenomen.dictionaries import DictionarySpec
from prenomen.models import Gender, LLMAuthorResponse, LLMResponse, ReasoningCode

ANSWER = LLMResponse(
    author=LLMAuthorResponse(
        first_name="stub",
        last_name="stub",
        gender=Gender.FEMALE,
        confidence=0.42,
        reasoning_code=ReasoningCode.LINGUISTIC_PATTERN,
    )
)


class _Completions:
    def __init__(self, client):
        self._c = client

    def parse(self, *, model, messages, response_format, **kwargs):
        prompt = messages[0]["content"]
        with self._c.lock:
            self._c.calls.append(prompt)
            n = len(self._c.calls)
        self._c.models.append(model)
        if self._c.delay:
            time.sleep(self._c.delay)
        if any(token in prompt for token in self._c.stall_on):
            self._c.released.wait(timeout=10)
        if any(token in prompt for token in self._c.fail_on):
            raise RuntimeError("stub endpoint said 503")
        if self._c.fail_every and n % self._c.fail_every == 0:
            raise RuntimeError(f"stub endpoint said 503 (call {n})")
        if any(token in prompt for token in self._c.null_on):
            return _Response(None)
        return _Response(self._c.answer)


class _Message:
    def __init__(self, parsed):
        self.parsed = parsed


class _Choice:
    def __init__(self, parsed):
        self.message = _Message(parsed)


class _Response:
    def __init__(self, parsed):
        self.choices = [_Choice(parsed)]


class StubClient:
    """Stands in for the OpenAI client, recording every prompt it is sent."""

    def __init__(
        self,
        *,
        fail_on=(),
        null_on=(),
        stall_on=(),
        fail_every=0,
        delay=0.0,
        answer=ANSWER,
    ):
        self.calls: list[str] = []
        self.models: list[str] = []
        self.lock = threading.Lock()
        self.closed = False
        self.fail_on = fail_on
        self.null_on = null_on
        self.stall_on = stall_on
        self.fail_every = fail_every
        self.delay = delay
        self.answer = answer
        self.released = threading.Event()
        self.chat = type("chat", (), {"completions": _Completions(self)})()

    def release(self):
        """Let anything waiting in ``stall_on`` proceed."""
        self.released.set()

    def close(self):
        self.closed = True


@pytest.fixture
def stub():
    return StubClient()


def counts_spec(path, name="d", **over):
    cfg = dict(
        name=name,
        path=str(path),
        format="counts",
        separator=",",
        name_col="name",
        male_col="male",
        female_col="female",
    )
    cfg.update(over)
    return DictionarySpec(**cfg)


@pytest.fixture
def dictionary(tmp_path):
    """One small dictionary: marie is conclusively female, andrea is a coin toss."""
    path = tmp_path / "d.csv"
    path.write_text(
        "name,male,female\nmarie,3,97\nalan,97,3\nandrea,50,50\n", encoding="utf-8"
    )
    return counts_spec(path)
