"""Concurrent callers asking the same question share one request.

Carried over from the 1.x asyncio tests, which used asyncio.shield and a task map;
the thread version uses one lock over the cache and an in-flight map of Futures. The
properties being defended are identical, and they are the ones that decide the API
bill on a corpus-scale run: ask once, never remember a failure.
"""

import threading

from prenomen import Gender, NameQuery, Prenomen, Verdict
from conftest import StubClient


def engine(stub, dictionary=None, **over):
    kwargs = dict(
        model="stub-model",
        base_url="http://stub/v1",
        api_key="x",
        dictionaries=[dictionary] if dictionary is not None else [],
        client=stub,
        max_workers=16,
    )
    kwargs.update(over)
    return Prenomen(**kwargs)


def in_parallel(fn, count):
    """Run fn(i) on `count` threads and return the results, or raise what they did."""
    results: list = [None] * count
    errors: list = []

    def run(i):
        try:
            results[i] = fn(i)
        except BaseException as exc:  # pragma: no cover - surfaces a real failure
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a caller never finished"
    if errors:
        raise errors[0]
    return results


def test_concurrent_callers_for_one_name_make_one_request():
    stub = StubClient(stall_on=("Andrea",))
    p = engine(stub)
    started = threading.Event()

    def ask(_):
        started.set()
        return p.infer("Andrea", "Rossi")

    releaser = threading.Thread(
        target=lambda: (started.wait(timeout=10), threading.Event().wait(0.2),
                        stub.release())
    )
    releaser.start()
    results = in_parallel(ask, 24)
    releaser.join(timeout=10)

    assert len(stub.calls) == 1, f"{len(stub.calls)} requests for one name"
    assert all(r.gender is Gender.FEMALE for r in results)
    assert all(r.decided_by is Verdict.MODEL for r in results)
    # Exactly one caller owned the request; the rest either waited on it or hit the
    # cache it left behind.
    assert sum(1 for r in results if not r.cached) >= 1


def test_a_batch_of_one_repeated_name_makes_one_request(dictionary):
    stub = StubClient(delay=0.05)
    p = engine(stub, dictionary)
    results = list(p.infer_many([("Andrea", "Same")] * 200))
    assert len(results) == 200
    assert len(stub.calls) == 1


def test_distinct_country_contexts_are_not_shared():
    stub = StubClient(delay=0.02)
    p = engine(stub)
    queries = [NameQuery("Andrea", "Rossi", countries=c)
               for c in ("IT", "FR", "IT", "FR", "DE")]
    results = list(p.infer_many(queries))
    assert len(results) == 5
    assert len(stub.calls) == 3, stub.calls


def test_distinct_prompt_contexts_are_not_shared():
    # Same name, same countries: only the label or the extra context differs, and
    # each is a different prompt, so each needs its own request.
    stub = StubClient(delay=0.02)
    p = engine(stub)
    variants = [
        dict(),
        dict(country_label="country"),
        dict(context={"Nationality": "FR"}),
        dict(context={"Nationality": "IT"}),
        dict(country_label="country", context={"Nationality": "FR"}),
    ]
    queries = [NameQuery("Andrea", "Rossi", countries="IT", **v)
               for v in variants * 4]
    results = list(p.infer_many(queries))
    assert len(results) == 20
    assert len(stub.calls) == 5, stub.calls
    assert len(set(stub.calls)) == 5


def test_concurrent_callers_with_different_context_do_not_share_one_request():
    stub = StubClient(stall_on=("Andrea",))
    p = engine(stub)
    started = threading.Event()

    def ask(i):
        started.set()
        return p.infer("Andrea", "Rossi", context={"Nationality": ("FR", "IT")[i % 2]})

    releaser = threading.Thread(
        target=lambda: (started.wait(timeout=10), threading.Event().wait(0.2),
                        stub.release())
    )
    releaser.start()
    results = in_parallel(ask, 12)
    releaser.join(timeout=10)
    assert len(stub.calls) == 2, f"{len(stub.calls)} requests for two contexts"
    assert {r.context for r in results} == {(("Nationality", "FR"),),
                                            (("Nationality", "IT"),)}


def test_a_failed_shared_request_is_not_remembered():
    stub = StubClient(fail_on=("Andrea",))
    p = engine(stub)
    results = in_parallel(lambda _: p.infer("Andrea", "Rossi"), 8)
    assert all(r.decided_by is Verdict.ERROR for r in results)
    # Every waiter saw the failure, but nothing was cached, so a later call retries.
    p.infer("Andrea", "Rossi")
    assert len(stub.calls) > 1
    assert p.cache_size == 0


def test_a_null_answer_is_not_remembered():
    stub = StubClient(null_on=("Andrea",))
    p = engine(stub)
    p.infer("Andrea", "Rossi")
    p.infer("Andrea", "Rossi")
    assert len(stub.calls) == 2
    assert p.cache_size == 0


def test_an_unexpected_error_in_the_owner_does_not_hang_the_waiters(monkeypatch):
    # The owner holds the slot every waiter is blocked on. If it dies without
    # publishing a result, they wait for ever.
    stub = StubClient()
    p = engine(stub)
    gate = threading.Event()

    def exploding(query, matches):
        gate.wait(timeout=10)
        raise MemoryError("the owner died")

    monkeypatch.setattr(p, "_call_model", exploding)

    outcomes: list = []

    def ask(_):
        try:
            outcomes.append(p.infer("Andrea", "Rossi"))
        except MemoryError:
            outcomes.append("raised")

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "waiters hung on a dead owner"
    assert len(outcomes) == 6
    # The slot is released either way, so the next call is not poisoned.
    assert p._in_flight == {}


def test_the_answer_is_shared_verbatim_with_every_waiter():
    stub = StubClient(stall_on=("Andrea",))
    p = engine(stub)
    started = threading.Event()

    def ask(_):
        started.set()
        return p.infer("Andrea", "Rossi", record="mine")

    releaser = threading.Thread(
        target=lambda: (started.wait(timeout=10), threading.Event().wait(0.2),
                        stub.release())
    )
    releaser.start()
    results = in_parallel(ask, 12)
    releaser.join(timeout=10)

    assert len({(r.gender, r.confidence, r.reasoning_code) for r in results}) == 1
    # The shared answer must not leak one caller's passthrough to another.
    assert all(r.record == "mine" for r in results)


def test_a_bypassed_name_never_enters_the_shared_path(dictionary):
    stub = StubClient()
    p = engine(stub, dictionary)
    results = in_parallel(lambda _: p.infer("Marie", "Curie"), 16)
    assert all(r.decided_by is Verdict.DICTIONARY for r in results)
    assert stub.calls == []
    assert p.cache_size == 0
