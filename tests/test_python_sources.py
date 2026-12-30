from pathlib import Path
import py_compile


def test_all_python_files_compile():
    root = Path(__file__).resolve().parents[1]
    for path in root.rglob("*.py"):
        if ".venv" not in path.parts:
            py_compile.compile(str(path), doraise=True)
