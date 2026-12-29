"""In-process end-to-end GUI QA: select image -> real inference -> history."""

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
    image = ImageGrab.grab(window=int(app.wm_frame(), 16))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print("saved", path, image.size, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    app = VOSR2Studio(home=args.data_dir, initial_page="workspace")
    app.title("超清工坊 · QA")
    state = {"start": 0.0, "progress_shot": False, "finished": False}

    def begin() -> None:
        app.select_image(args.input)
        app.update()
        capture(app, out / "qa-01-selected.png")
        state["start"] = time.monotonic()
        app.start_processing()
        app.after(200, tick)

    def tick() -> None:
        if app.processing:
            elapsed = time.monotonic() - state["start"]
            if elapsed > args.timeout:
                print("TIMEOUT", flush=True)
                app.cancel_processing()
                app.after(1200, app.destroy)
                return
            event = app.workspace._progress_event
            fraction = float(event.get("fraction", 0.0))
            if not state["progress_shot"] and fraction >= 0.25:
                state["progress_shot"] = True
                capture(app, out / "qa-02-progress.png")
            app.after(200, tick)
            return
        if not state["finished"]:
            state["finished"] = True
            app.after(900, finish)

    def finish() -> None:
        capture(app, out / "qa-03-result.png")
        records = app.store.load_history()
        print("history_count", len(records), flush=True)
        if records:
            print("latest", records[0].get("output_path"), records[0].get("width"), records[0].get("height"), flush=True)
        app.navigate("history")
        app.after(700, lambda: (capture(app, out / "qa-04-history.png"), show_models()))

    def show_models() -> None:
        app.navigate("models")
        app.after(700, lambda: (capture(app, out / "qa-05-models-installed.png"), app.destroy()))

    app.after(550, begin)
    app.mainloop()


if __name__ == "__main__":
    main()
