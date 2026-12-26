import pytest

import more_itertools as mi


SEQ = "AABCADEAF"  # 'A' occurs at indexes 0, 1, 4, 7


def _general(items):
    return iter(items)


@pytest.mark.parametrize(
    "start, stop, expected",
    [
        (0, None, [0, 1, 4, 7]),
        (1, None, [1, 4, 7]),
        (1, 7, [1, 4]),
        (-3, None, [7]),
        (-8, None, [1, 4, 7]),
        (-100, None, [0, 1, 4, 7]),
        (None, -2, [0, 1, 4]),
        (0, -2, [0, 1, 4]),
        (-5, -1, [4, 7]),
        (-9, -8, [0]),
        (-1, None, []),
        (-2, None, [7]),
        (-1, -1, []),
        (3, 3, []),
        (5, 2, []),
        (0, 100, [0, 1, 4, 7]),
    ],
)
def test_sequence_and_general_iterable_agree(start, stop, expected):
    kwargs = {}
    if start is not None:
        kwargs["start"] = start
    if stop is not None:
        kwargs["stop"] = stop
    assert list(mi.iter_index(SEQ, "A", **kwargs)) == expected
    assert list(mi.iter_index(_general(SEQ), "A", **kwargs)) == expected


def test_issue_examples():
    assert list(mi.iter_index(iter(SEQ), "A", start=-3)) == [7]
    assert list(mi.iter_index(iter(SEQ), "A", stop=-2)) == [0, 1, 4]
    assert list(mi.iter_index(iter(SEQ), "A", start=-5, stop=-1)) == [4, 7]


def test_general_iterable_negative_start_stop_keyword_and_positional():
    assert list(mi.iter_index(iter(SEQ), "A", -3)) == [7]
    assert list(mi.iter_index(iter(SEQ), "A", -5, -1)) == [4, 7]


def test_general_iterable_no_match_with_negative_bounds():
    assert list(mi.iter_index(iter(SEQ), "Z", start=-3)) == []


def test_general_iterable_generator_input():
    gen = (c for c in SEQ)
    assert list(mi.iter_index(gen, "A", start=-5, stop=-1)) == [4, 7]


def test_general_iterable_non_scalar_value_with_negative_start():
    data = [[0, 1], [2, 3], [0, 1], [2, 3]]
    assert list(mi.iter_index(iter(data), [0, 1], start=-3)) == [2]
    assert list(mi.iter_index(data, [0, 1], start=-3)) == [2]


def test_general_iterable_is_consumed_once_and_yields_lazily():
    it = iter(SEQ)
    result = mi.iter_index(it, "A", start=-3)
    assert list(result) == [7]
    assert list(it) == []


def test_non_negative_general_iterable_unchanged():
    assert list(mi.iter_index(iter(SEQ), "A", start=1, stop=7)) == [1, 4]
    assert list(mi.iter_index(iter(SEQ), "A")) == [0, 1, 4, 7]
