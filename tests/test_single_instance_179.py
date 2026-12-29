"""Single-instance guard behaviour (1.7.9)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uhd_studio import single_instance  # noqa: E402


@unittest.skipUnless(os.name == "nt", "Windows named mutex")
class SingleInstanceTests(unittest.TestCase):
    def tearDown(self) -> None:
        single_instance.release_single_instance()

    def test_second_acquire_is_rejected_until_released(self) -> None:
        single_instance.release_single_instance()
        if not single_instance.acquire_single_instance():
            self.skipTest("another VOSR2 instance is already running")
        self.assertFalse(single_instance.acquire_single_instance())
        single_instance.release_single_instance()
        self.assertTrue(single_instance.acquire_single_instance())

    def test_missing_window_is_not_activated(self) -> None:
        self.assertFalse(
            single_instance.activate_existing_window(
                "UHDStudio 不存在窗口标题", timeout=0.4
            )
        )


if __name__ == "__main__":
    unittest.main()