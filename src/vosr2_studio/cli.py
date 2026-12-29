"""Command-line interface for power users and automated verification."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

from .config import ConfigStore, data_home
from .downloader import DownloadCancelled, DownloadProgress, ModelDownloader
from .export import output_extension, save_output_image
from .inference import create_engine, load_image_for_upscale
from .registry import MODELS, human_eta, human_speed, scales_for, supports_scale


def _progress_printer(event: DownloadProgress) -> None:
    percent = event.fraction * 100.0
    sys.stdout.write(
        f"\r{percent:5.1f}%  {event.done_bytes / (1024**2):7.1f}/{event.total_bytes / (1024**2):.1f} MB"
        f"  {human_speed(event.speed_bps):>11}  ETA {human_eta(event.eta_seconds):<10} {event.stage:<12}"
    )
    sys.stdout.flush()
    if event.stage == "done":
        sys.stdout.write("\n")


def cmd_download(args: argparse.Namespace) -> int:
    store = ConfigStore(data_home(args.data_dir))
    model_dir = Path(args.model_dir or store.config.model_dir)
    cancel = threading.Event()
    downloader = ModelDownloader(
        model_dir,
        args.precision,
        mirror_key=args.mirror,
        connections=args.connections,
        progress_cb=_progress_printer,
        cancel_event=cancel,
    )
    try:
        root = downloader.download()
        print(f"模型已下载并校验：{root}")
        if args.json:
            print(json.dumps({"ok": True, "model_dir": str(root)}))
        return 0
    except DownloadCancelled as exc:
        print(f"\n{exc}")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"\n下载失败：{exc}", file=sys.stderr)
        return 1
    finally:
        downloader.close()


def cmd_upscale(args: argparse.Namespace) -> int:
    if args.precision not in MODELS:
        print(f"未知模型：{args.precision}", file=sys.stderr)
        return 2
    if not supports_scale(args.precision, args.scale):
        options = " / ".join(f"{value}×" for value in scales_for(args.precision))
        print(
            f"{MODELS[args.precision].name} 不支持 {args.scale}× 放大，可选倍率：{options}",
            file=sys.stderr,
        )
        return 2
    store = ConfigStore(data_home(args.data_dir))
    model_dir = Path(args.model_dir or store.config.model_dir)
    input_path = Path(args.input)
    output_path = Path(args.output)
    cancel = threading.Event()

    def on_event(event: dict) -> None:
        if args.json:
            print(json.dumps(event, ensure_ascii=False), flush=True)
        else:
            if event.get("type") == "progress":
                print(
                    f"\r{event.get('fraction', 0) * 100:5.1f}%  {event.get('message', '')}",
                    end="",
                    flush=True,
                )
            elif event.get("type") == "status":
                print(f"\n{event.get('message', '')}", flush=True)

    try:
        image = load_image_for_upscale(input_path)
        engine = create_engine(
            model_dir, args.precision, provider=args.provider, on_event=on_event
        )
        if not args.json:
            print()
        result, metadata = engine.upscale(image, args.scale, seed=args.seed)
        if output_path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            output_path = output_path.with_suffix(output_extension(args.output_format))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_name(output_path.name + ".writing")
        save_output_image(result, tmp, args.output_format)
        tmp.replace(output_path)
        metadata["output_path"] = str(output_path)
        metadata["output_format"] = args.output_format
        if args.json:
            print(json.dumps({"type": "done", "metadata": metadata}, ensure_ascii=False))
        else:
            print(
                f"\n完成：{output_path}  ({metadata['width']}×{metadata['height']}，"
                f"{metadata['elapsed_s']} 秒，{metadata['provider']}，{metadata.get('tiles', 1)} 个图块)"
            )
        engine.close()
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"\n超清放大失败：{exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vosr2-studio", description="超清工坊 CLI")
    parser.add_argument("--data-dir", help="数据目录（默认使用用户数据目录）")
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download-model", help="下载并校验模型")
    download.add_argument("--precision", choices=list(MODELS), default="int4")
    download.add_argument("--model-dir")
    download.add_argument("--mirror", default="auto")
    download.add_argument("--connections", type=int, default=16)
    download.add_argument("--json", action="store_true")
    download.set_defaults(func=cmd_download)

    upscale = sub.add_parser("upscale", help="放大一张图片")
    upscale.add_argument("--input", required=True)
    upscale.add_argument("--output", required=True)
    upscale.add_argument(
        "--scale",
        type=int,
        default=4,
        help="放大倍数（随模型而定：VOSR2 仅 4；Real-ESRGAN 2/4；4x-UltraSharp V2 2/3/4；Kandinsky 1/2/4）",
    )
    upscale.add_argument("--precision", choices=list(MODELS), default="int4")
    upscale.add_argument("--model-dir")
    upscale.add_argument("--provider", choices=["auto", "dml", "cpu", "cuda"], default="auto")
    upscale.add_argument("--output-format", choices=["png", "jpg"], default="png")
    upscale.add_argument("--seed", type=int, default=42)
    upscale.add_argument("--json", action="store_true")
    upscale.set_defaults(func=cmd_upscale)
    return parser


def cli_main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(cli_main())
