"""Tests for endpoint configuration: the key never comes from a committed file."""

import pytest

from prenomen.client import build_client, resolve_api_key


def test_the_named_environment_variable_supplies_the_key(monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-from-env")
    assert resolve_api_key(api_key_env="MY_KEY") == "sk-from-env"


def test_the_environment_wins_over_a_literal(monkeypatch):
    # A stale literal left in a config must never silently override the real key.
    monkeypatch.setenv("MY_KEY", "sk-from-env")
    assert resolve_api_key(api_key="stale-literal", api_key_env="MY_KEY") == "sk-from-env"


def test_an_unset_variable_is_reported_by_name(monkeypatch):
    monkeypatch.delenv("MY_KEY", raising=False)
    with pytest.raises(ValueError) as excinfo:
        resolve_api_key(api_key_env="MY_KEY")
    assert "MY_KEY" in str(excinfo.value)


def test_an_empty_variable_counts_as_unset(monkeypatch):
    # An exported-but-empty variable is the common shell mistake, and sending an
    # empty key produces an opaque 401 from the endpoint instead.
    monkeypatch.setenv("MY_KEY", "")
    with pytest.raises(ValueError, match="MY_KEY"):
        resolve_api_key(api_key_env="MY_KEY")


def test_a_literal_key_is_accepted_for_local_endpoints(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert resolve_api_key(api_key="dummy") == "dummy"


def test_neither_setting_falls_back_to_the_conventional_variable(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-conventional")
    assert resolve_api_key() == "sk-conventional"


def test_neither_setting_and_no_environment_falls_back_to_a_placeholder(monkeypatch):
    # Local servers that ignore authentication still want a non-empty string.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert resolve_api_key() == "dummy"


def test_a_trailing_slash_on_the_base_url_is_dropped():
    client = build_client("http://localhost:8000/v1/", "dummy")
    assert str(client.base_url).rstrip("/") == "http://localhost:8000/v1"


def test_the_sdk_carries_the_timeout_and_retry_settings():
    # These are the SDK's own, so a retry covers a timeout and not only an error
    # status -- which asyncio.wait_for in 1.x did not.
    client = build_client("http://x/v1", "dummy", timeout=5.0, max_retries=0)
    assert client.timeout == 5.0
    assert client.max_retries == 0


@pytest.mark.parametrize("base_url", ["", None, 0])
def test_an_endpoint_that_is_not_a_url_is_refused_with_an_example(base_url):
    with pytest.raises(ValueError) as excinfo:
        build_client(base_url, "dummy")
    assert "base_url" in str(excinfo.value)
    assert "https://api.openai.com/v1" in str(excinfo.value)
