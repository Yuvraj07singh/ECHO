"""The dataset downloader notices a dead connection instead of waiting forever."""

import sys
import time

from scripts.prepare_fs_more import run_watched


def test_a_stalled_download_is_stopped(tmp_path):
    start = time.monotonic()
    cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
    code, said = run_watched(cmd, tmp_path, "a*", stall=0.5, poll=0.1)
    assert code != 0 and "no data" in said
    assert time.monotonic() - start < 30


def test_a_finished_download_reports_its_output(tmp_path):
    cmd = [sys.executable, "-c", "print('403 Client Error'); raise SystemExit(1)"]
    assert run_watched(cmd, tmp_path, "a*", stall=30, poll=0.1) == (1, "403 Client Error")
