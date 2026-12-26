"""Tests for the ``allow_none`` default of by-value ``Enum`` fields."""

import sys
from enum import Enum
from pathlib import Path

import pytest

# This task's pyproject.toml makes pytest use the task directory as its rootdir, so
# the repo-root conftest.py, which would put ``src`` on sys.path, is not loaded.
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from marshmallow import Schema, ValidationError, fields  # noqa: E402


class Maybe(Enum):
    yes = "y"
    no = None


class Falsy(Enum):
    zero = 0
    empty = ""
    false_text = "None"


BY_VALUE = [True, fields.String, fields.String()]


@pytest.mark.parametrize("by_value", BY_VALUE)
def test_none_member_allows_none_by_default(by_value):
    field = fields.Enum(Maybe, by_value=by_value)
    assert field.allow_none is True
    assert field.deserialize(None) is None


@pytest.mark.parametrize("by_value", BY_VALUE)
def test_explicit_allow_none_false_is_honored(by_value):
    field = fields.Enum(Maybe, by_value=by_value, allow_none=False)
    assert field.allow_none is False
    with pytest.raises(ValidationError, match="Field may not be null."):
        field.deserialize(None)


def test_explicit_allow_none_true_is_honored():
    assert fields.Enum(Maybe, by_value=True, allow_none=True).deserialize(None) is None
    assert fields.Enum(Falsy, by_value=True, allow_none=True).deserialize(None) is None


def test_allow_none_passed_as_none_is_treated_as_unset():
    assert fields.Enum(Maybe, by_value=True, allow_none=None).allow_none is True
    assert fields.Enum(Falsy, by_value=True, allow_none=None).allow_none is False


@pytest.mark.parametrize("by_value", BY_VALUE)
def test_enum_without_none_member_rejects_none(by_value):
    field = fields.Enum(Falsy, by_value=by_value)
    assert field.allow_none is False
    with pytest.raises(ValidationError, match="Field may not be null."):
        field.deserialize(None)


def test_by_name_rejects_none_even_with_none_member():
    field = fields.Enum(Maybe)
    assert field.allow_none is False
    with pytest.raises(ValidationError, match="Field may not be null."):
        field.deserialize(None)
    assert field.deserialize("no") is Maybe.no


def test_load_default_none_still_allows_none():
    field = fields.Enum(Falsy, by_value=True, load_default=None)
    assert field.allow_none is True
    assert field.deserialize(None) is None


def test_non_none_values_are_unaffected():
    field = fields.Enum(Maybe, by_value=True)
    assert field.deserialize("y") is Maybe.yes
    with pytest.raises(ValidationError, match="Must be one of: y, None."):
        field.deserialize("other")


def test_none_member_serializes_to_none():
    field = fields.Enum(Maybe, by_value=True)
    assert field.serialize("answer", {"answer": Maybe.no}) is None
    assert field.serialize("answer", {"answer": Maybe.yes}) == "y"


def test_schema_load_accepts_none():
    class MaybeSchema(Schema):
        answer = fields.Enum(Maybe, by_value=True, required=True)

    assert MaybeSchema().load({"answer": None}) == {"answer": None}
    assert MaybeSchema().load({"answer": "y"}) == {"answer": Maybe.yes}
    with pytest.raises(ValidationError) as excinfo:
        MaybeSchema().load({})
    assert excinfo.value.messages == {"answer": ["Missing data for required field."]}


@pytest.mark.parametrize(
    "field",
    [
        fields.Enum(Maybe, by_value=True, allow_none=False),
        fields.Enum(Falsy, by_value=True),
        fields.Enum(Maybe),
    ],
)
def test_schema_load_rejects_none(field):
    schema = Schema.from_dict({"answer": field})()
    with pytest.raises(ValidationError) as excinfo:
        schema.load({"answer": None})
    assert excinfo.value.messages == {"answer": ["Field may not be null."]}
