from decimal import Decimal as D
from fractions import Fraction as F

from more_itertools import numeric_range


class TestSingleElementEquality:
    def test_step_ignored_for_single_element(self):
        a = numeric_range(D(0), D(1), D(1))
        b = numeric_range(D(0), D(1), D(5))
        assert a == b
        assert b == a

    def test_int_single_element_matches_builtin_range(self):
        assert numeric_range(0, 1, 1) == numeric_range(0, 1, 5)
        assert range(0, 1, 1) == range(0, 1, 5)

    def test_negative_step_single_element(self):
        a = numeric_range(D(3), D(2), D(-1))
        b = numeric_range(D(3), D(2), D(-4))
        assert list(a) == [D(3)]
        assert a == b

    def test_fraction_single_element(self):
        a = numeric_range(F(1, 2), F(3, 4), F(1, 4))
        b = numeric_range(F(1, 2), F(3, 4), F(1))
        assert list(a) == [F(1, 2)]
        assert a == b
        assert hash(a) == hash(b)

    def test_single_element_different_start_unequal(self):
        a = numeric_range(D(0), D(1), D(1))
        b = numeric_range(D(1), D(2), D(1))
        assert a != b

    def test_single_element_hash_equal(self):
        a = numeric_range(D(0), D(1), D(1))
        b = numeric_range(D(0), D(1), D(5))
        assert hash(a) == hash(b)

    def test_single_element_hash_usable_in_set(self):
        s = {numeric_range(D(0), D(1), D(1)), numeric_range(D(0), D(1), D(5))}
        assert len(s) == 1


class TestMultiElementUnchanged:
    def test_same_start_step_and_length_equal(self):
        a = numeric_range(0, 10, 2)
        b = numeric_range(0, 9, 2)
        assert list(a) == [0, 2, 4, 6, 8]
        assert a == b
        assert hash(a) == hash(b)

    def test_different_step_unequal(self):
        a = numeric_range(0, 10, 2)
        b = numeric_range(0, 10, 1)
        assert a != b

    def test_different_length_unequal(self):
        a = numeric_range(0, 10, 2)
        b = numeric_range(0, 6, 2)
        assert a != b

    def test_different_start_unequal(self):
        a = numeric_range(0, 10, 2)
        b = numeric_range(1, 11, 2)
        assert a != b

    def test_single_and_multi_element_unequal(self):
        single = numeric_range(0, 1, 1)
        multi = numeric_range(0, 2, 1)
        assert single != multi
        assert multi != single


class TestEmptyRanges:
    def test_empty_ranges_equal_regardless_of_args(self):
        assert numeric_range(0, 0, 1) == numeric_range(5, 5, 3)
        assert numeric_range(0, 0, 1) == numeric_range(D(0), D(0), D(2))

    def test_empty_hash_equal(self):
        assert hash(numeric_range(0, 0, 1)) == hash(numeric_range(5, 5, 3))

    def test_empty_not_equal_to_single_element(self):
        assert numeric_range(0, 0, 1) != numeric_range(0, 1, 1)


class TestNonRangeOperands:
    def test_not_equal_to_list(self):
        assert numeric_range(0, 1, 1) != [0]
