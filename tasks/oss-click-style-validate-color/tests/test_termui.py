import os
import sys

import pytest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import click  # noqa: E402
from click.termui import style  # noqa: E402


def test_fg_zero_emits_256_color_code():
    assert "38;5;0" in click.style("x", fg=0)


def test_bg_zero_emits_256_color_code():
    assert "48;5;0" in click.style("x", bg=0)


def test_fg_zero_exact_output():
    assert style("x", fg=0) == "\033[38;5;0mx\033[0m"


def test_bg_zero_exact_output():
    assert style("x", bg=0) == "\033[48;5;0mx\033[0m"


@pytest.mark.parametrize("index", [1, 16, 128, 255])
def test_palette_indices_in_range(index):
    assert style("x", fg=index) == f"\033[38;5;{index}mx\033[0m"
    assert style("x", bg=index) == f"\033[48;5;{index}mx\033[0m"


@pytest.mark.parametrize("index", [256, 999, -1, -100])
def test_out_of_range_index_raises_value_error(index):
    with pytest.raises(ValueError):
        style("x", fg=index)
    with pytest.raises(ValueError):
        style("x", bg=index)


def test_unknown_name_raises_value_error_for_fg():
    with pytest.raises(ValueError, match="chartreuse-ish"):
        style("x", fg="chartreuse-ish")


def test_unknown_name_raises_value_error_for_bg():
    with pytest.raises(ValueError, match="chartreuse-ish"):
        style("x", bg="chartreuse-ish")


def test_unknown_name_is_not_type_error():
    with pytest.raises(ValueError):
        style("x", fg="nope")
    try:
        style("x", fg="nope")
    except TypeError:
        pytest.fail("unknown color name must not raise TypeError")
    except ValueError:
        pass


def test_named_color_red_unchanged():
    assert style("x", fg="red") == "\033[31mx\033[0m"


def test_named_bg_color_unchanged():
    assert style("x", bg="red") == "\033[41mx\033[0m"


def test_bright_named_color_unchanged():
    assert style("x", fg="bright_cyan") == "\033[96mx\033[0m"


def test_reset_name_still_accepted():
    assert style("x", fg="reset") == "\033[39mx\033[0m"


def test_rgb_triple_fg_unchanged():
    assert style("x", fg=(255, 0, 0)) == "\033[38;2;255;0;0mx\033[0m"


def test_rgb_triple_bg_unchanged():
    assert style("x", bg=(0, 128, 255)) == "\033[48;2;0;128;255mx\033[0m"


def test_fg_and_bg_together_with_zero():
    assert style("x", fg=0, bg=0) == "\033[38;5;0m\033[48;5;0mx\033[0m"


def test_empty_string_name_raises_value_error():
    with pytest.raises(ValueError):
        style("x", fg="")


def test_no_color_emits_no_color_code():
    assert style("x") == "x\033[0m"
    assert style("x", reset=False) == "x"
