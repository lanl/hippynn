import os
import subprocess
import sys
from pathlib import Path

import pytest

import hippynn


@pytest.mark.parametrize(
    "source, message",
    [
        ("", "PYSEQM interface was not importable"),  # Installed, but without what the interface needs.
        ("raise RuntimeError('broken')", "PYSEQM was not importable"),
    ],
)
def test_import_with_broken_pyseqm(tmp_path, source, message):
    (tmp_path / "seqm.py").write_text(source)
    paths = [str(tmp_path), str(Path(hippynn.__file__).parents[1]), os.environ.get("PYTHONPATH", "")]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    code = "import hippynn; print('graphs' in dir(hippynn), 'pyseqm_interface' in dir(hippynn))"
    result = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "False"]
    assert message in result.stderr
