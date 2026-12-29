"""Development-only visual QA harness.

It creates the real Tk application in-process, drives its own callbacks and
captures only that application window. No synthetic OS input is used.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import ImageGrab

from vosr2_studio.ui.app import VOSR2Studio


def capture(app: VOSR2Studio, path: Path) -> None:
    app.update_idletasks()
    app.update()
    hwnd = int(app.wm_frame(), 16)
    image = ImageGrab.grab(window=hwnd)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print(f"saved {path} {image.size}")


def simple(app: VOSR2Studio, out: Path, scenario: str) -> None:
    if scenario == "models":
        app.navigate("models")
        app.after(900, lambda: (capture(app, out / "shot-models.png"), app.destroy()))
    elif scenario == "settings":
        app.navigate("settings")
        app.after(900, lambda: (capture(app, out / "shot-settings.png"), app.destroy()))
    elif scenario == "history":
        app.navigate("history")
        app.after(900, lambda: (capture(app, out / "shot-history.png"), app.destroy()))
    elif scenario == "workspace":
        app.after(700, lambda: (capture(app, out / "shot-workspace.png"), app.destroy()))
    else:
        raise SystemExit("unknown scenario")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default=str(ROOT / "screenshots"))
    parser.add_argument("--scenario", default="workspace")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    app = VOSR2Studio(home=args.data_dir, initial_page="workspace")
    app.title("超清工坊 · QA")
    simple(app, out, args.scenario)
    app.mainloop()


if __name__ == "__main__":
    main()

