"""Add each VulcanBench task's package directory to sys.path when pytest collects tests under tasks/<name>/."""
from pathlib import Path
import sys

_TASKS_DIR = Path(__file__).resolve().parent / "tasks"


def pytest_collect_file(file_path, parent):  # noqa: ARG001
    p = Path(str(file_path)).resolve()
    try:
        rel = p.relative_to(_TASKS_DIR)
    except ValueError:
        return None
    if not rel.parts:
        return None
    task_root = _TASKS_DIR / rel.parts[0]
    src_dir = task_root / "src"
    target = str(src_dir if src_dir.is_dir() else task_root)
    if target not in sys.path:
        sys.path.insert(0, target)
    return None
