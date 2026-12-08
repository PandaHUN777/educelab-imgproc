import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6QtAds")

# Uses the app's own settings namespace, redirected to an INI file under the
# temporary HOME so tests never touch the real preferences
PREAMBLE = """
import os
from PySide6.QtCore import QSettings
from educelab.imgproc.editor.main import set_app_info
set_app_info()
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, os.environ["HOME"])
"""

SCRIPT = """
from PySide6.QtWidgets import QApplication
from educelab.imgproc.editor.main_window import MainWindow
app = QApplication([])
w = MainWindow()
w.show()
w.close()
"""

# Closes the window while a pipeline job is still running
BUSY_SCRIPT = """
import time
import numpy as np
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication
from educelab.imgproc.editor.main_window import MainWindow
from educelab.imgproc.editor.workers import ProcessImageRunnable

def slow(img):
    time.sleep(0.5)
    return img

app = QApplication([])
w = MainWindow()
w.show()
r = ProcessImageRunnable(np.zeros((4, 4), np.uint8), slow, 0)
r.signals.pipelineComplete.connect(w._on_pipeline_complete)
QThreadPool.globalInstance().start(r)
w.close()
"""


def _run(script, tmp_path):
    env = {"QT_QPA_PLATFORM": "offscreen", "HOME": str(tmp_path)}
    return subprocess.run(
        [sys.executable, "-c", PREAMBLE + script],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=60,
    )


@pytest.mark.parametrize("script", [SCRIPT, BUSY_SCRIPT], ids=["idle", "busy"])
def test_main_window_closes_without_errors(script, tmp_path):
    # Runs out of process: the bugs only show at interpreter shutdown
    res = _run(script, tmp_path)
    assert res.returncode == 0
    assert "Traceback" not in res.stderr
    assert (tmp_path / "EduceLab" / "ImgProc.ini").is_file()


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [(np.uint8, 1), (np.uint16, 257), (np.float32, 1 / 255)],
)
def test_gray_alpha_preview_rounds_each_pixel(dtype, scale):
    from educelab.imgproc.editor.util import ndarray_to_qimage

    pixels = [(201, 128), (200, 127), (255, 0), (42, 255), (128, 128), (0, 64)]
    image = (np.array(pixels).reshape(2, 3, 2) * scale).astype(dtype)
    preview = ndarray_to_qimage(image)

    assert (preview.width(), preview.height()) == (3, 2)
    assert [
        preview.pixelColor(x, y).getRgb()
        for y in range(preview.height())
        for x in range(preview.width())
    ] == [
        (101, 101, 101, 128),
        (100, 100, 100, 127),
        (0, 0, 0, 0),
        (42, 42, 42, 255),
        (64, 64, 64, 128),
        (0, 0, 0, 64),
    ]
