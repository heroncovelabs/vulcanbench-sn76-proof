import io
import pathlib
import sys

import pytest

# Make the task's package importable even when the root conftest does not
# register it (e.g. when this file is collected directly).
_SRC = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import click  # noqa: E402
import click._termui_impl  # noqa: E402
from click._termui_impl import AFTER_BAR  # noqa: E402
from click._termui_impl import ProgressBar  # noqa: E402


@pytest.fixture
def tty(monkeypatch):
    monkeypatch.setattr(click._termui_impl, "isatty", lambda _: True)


def _iterate(length, update_min_steps):
    stream = io.StringIO()
    with click.progressbar(
        range(length),
        show_pos=True,
        update_min_steps=update_min_steps,
        file=stream,
    ) as bar:
        for _ in bar:
            pass
    return stream.getvalue(), bar


@pytest.mark.parametrize("update_min_steps", [1, 2, 4, 5, 7, 10, 20, 25])
def test_iter_final_render_reaches_length(tty, update_min_steps):
    value, bar = _iterate(20, update_min_steps)
    assert "20/20" in value
    assert bar.pos == 20
    assert bar.finished


@pytest.mark.parametrize("update_min_steps", [7, 25])
def test_non_dividing_or_exceeding_threshold_ends_at_full(tty, update_min_steps):
    value, _ = _iterate(20, update_min_steps)
    assert "20/20" in value


def test_threshold_exceeding_length_shows_full_bar(tty):
    value, bar = _iterate(20, 25)
    assert bar.pos == 20
    assert bar.format_bar() == "#" * bar.width
    assert "20/20" in value


def test_explicit_update_flushes_on_exit(tty):
    stream = io.StringIO()
    with click.progressbar(
        length=20, show_pos=True, update_min_steps=7, file=stream
    ) as bar:
        for _ in range(20):
            bar.update(1)
        assert bar.pos == 14
    assert bar.pos == 20
    assert "20/20" in stream.getvalue()


def test_explicit_update_single_call_exceeding_threshold(tty):
    stream = io.StringIO()
    with click.progressbar(
        length=20, show_pos=True, update_min_steps=25, file=stream
    ) as bar:
        bar.update(20)
    assert bar.pos == 20
    assert "20/20" in stream.getvalue()


def test_update_below_threshold_is_pending(tty):
    bar = ProgressBar(None, length=20, update_min_steps=7, file=io.StringIO())
    bar.entered = True
    bar.update(3)
    assert bar.pos == 0
    assert bar._completed_intervals == 3


def test_finish_flushes_pending_steps(tty):
    bar = ProgressBar(None, length=20, update_min_steps=7, file=io.StringIO())
    bar.entered = True
    bar.update(5)
    bar.finish()
    assert bar.pos == 5
    assert bar._completed_intervals == 0
    assert bar.finished


def test_finish_without_pending_steps_is_noop(tty):
    bar = ProgressBar(None, length=20, file=io.StringIO())
    bar.finish()
    assert bar.pos == 0
    assert bar.finished


def test_render_finish_flushes_and_writes_newline(tty):
    stream = io.StringIO()
    bar = ProgressBar(
        None,
        length=20,
        update_min_steps=7,
        show_pos=True,
        bar_template="%(bar)s %(info)s",
        file=stream,
    )
    bar.entered = True
    bar.update(3)
    bar.render_finish()
    assert bar.pos == 3
    assert bar._completed_intervals == 0
    value = stream.getvalue()
    assert "3/20" in value
    assert value.endswith(AFTER_BAR)


def test_render_finish_without_tty_does_not_flush(monkeypatch):
    monkeypatch.setattr(click._termui_impl, "isatty", lambda _: False)
    bar = ProgressBar(None, length=20, update_min_steps=7, file=io.StringIO())
    bar.entered = True
    bar.update(3)
    bar.render_finish()
    assert bar.pos == 0
    assert bar._completed_intervals == 3


def test_render_finish_hidden_does_not_flush(tty):
    bar = ProgressBar(
        None, length=20, update_min_steps=7, hidden=True, file=io.StringIO()
    )
    bar.entered = True
    bar.update(3)
    bar.render_finish()
    assert bar.pos == 0
    assert bar._completed_intervals == 3


def test_non_tty_iteration_yields_all_items(monkeypatch):
    monkeypatch.setattr(click._termui_impl, "isatty", lambda _: False)
    stream = io.StringIO()
    with click.progressbar(range(20), update_min_steps=7, file=stream) as bar:
        items = list(bar)
    assert items == list(range(20))
