"""The double a test asked for is gone for the next test, which did not ask.

The leak check of ``tests/conftest.py`` reads the registration order only. A fixture that restored the order and left
the adapter table behind would pass that check, and a test that takes the double from another module without asking
for it would pass or fail by what ran before it.
"""

from __future__ import annotations

import pytest

from tests.test_registry_leak_check import _child_session

pytestmark = pytest.mark.contract("adapter-registry-leak")

_ASKS_THEN_DOES_NOT = """
import pytest

from hhemt.adapters import registry
from tests.adapter_double.double_adapter import DOUBLE_KEY


@pytest.fixture(autouse=True)
def _two_pass_fallback_on_for_listed_files():
    yield


def test_asks(registered_double):
    assert registry.get(DOUBLE_KEY) is registered_double


def test_does_not_ask():
    assert DOUBLE_KEY not in registry.keys()
    with pytest.raises(registry.AdapterKeyError):
        registry.get(DOUBLE_KEY)
"""


def test_a_test_that_does_not_ask_cannot_reach_the_double_an_earlier_test_asked_for(tmp_path):
    result = _child_session(tmp_path, _ASKS_THEN_DOES_NOT)

    assert result.returncode == pytest.ExitCode.OK, result.stdout + result.stderr
    assert "2 passed" in result.stdout, result.stdout
