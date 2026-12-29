"""PyInstaller entry script."""

import multiprocessing
import sys


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from uhd_studio.app_entry import main

    sys.exit(main())

