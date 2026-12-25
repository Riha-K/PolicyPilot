import os

import pytest

from app.config import _float, _int


def _with_env(name, value, fn):
    old = os.environ.get(name)
    try:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        return fn()
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def test_int_uses_default_when_unset_or_blank():
    assert _with_env("PP_TEST_INT", None, lambda: _int("PP_TEST_INT", 7)) == 7
    assert _with_env("PP_TEST_INT", "  ", lambda: _int("PP_TEST_INT", 7)) == 7


def test_int_reads_value():
    assert _with_env("PP_TEST_INT", "12", lambda: _int("PP_TEST_INT", 7)) == 12


def test_int_rejects_garbage():
    with pytest.raises(ValueError):
        _with_env("PP_TEST_INT", "abc", lambda: _int("PP_TEST_INT", 7))


def test_float_reads_value_and_default():
    assert _with_env("PP_TEST_FLOAT", "0.4", lambda: _float("PP_TEST_FLOAT", 0.25)) == 0.4
    assert _with_env("PP_TEST_FLOAT", None, lambda: _float("PP_TEST_FLOAT", 0.25)) == 0.25
