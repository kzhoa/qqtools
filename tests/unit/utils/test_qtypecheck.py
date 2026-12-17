import pytest

from qqtools.utils.qtypecheck import ensure_scala, str2number


def test_str2number_parses_int_and_float():
    assert str2number("42") == 42
    assert isinstance(str2number("42"), int)
    assert str2number("3.5") == 3.5
    assert isinstance(str2number("3.5"), float)
    assert ensure_scala("7") == 7


def test_str2number_raises_on_invalid_input():
    with pytest.raises(ValueError, match="None or empty"):
        str2number(None)
    with pytest.raises(ValueError, match="None or empty"):
        str2number("")
    with pytest.raises(TypeError, match="expect string"):
        str2number(123)
    with pytest.raises(ValueError, match="not a valid number"):
        str2number("abc")
