from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


DEFAULT_RESOLUTIONS = ["640x360", "1280x720", "1920x1080", "2560x1440", "3840x2160"]
DEFAULT_BACKENDS = ["onnxruntime", "openvino-cpu", "openvino-gpu0"]
DEFAULT_TMP_DIR = Path(".benchmark_tmp") / "ocr_latency"
OPENVINO_ENV_DEFAULTS = {
    "OCR_OPENVINO_CACHE_SIZE": "16",
    "OCR_OPENVINO_BUCKETS": "1",
    "OCR_OPENVINO_DET_MAX_HEIGHT": "4096",
    "OCR_OPENVINO_DET_MAX_WIDTH": "4096",
    "OCR_OPENVINO_PREWARM": "0",
}
OPENVINO_ENV_KEYS = ["OCR_OPENVINO_CACHE_DIR", *OPENVINO_ENV_DEFAULTS.keys()]
SUMMARY_BACKENDS = [
    ("onnxruntime", "ONNX"),
    ("openvino-cpu", "OpenVINO CPU"),
    ("openvino-gpu0", "OpenVINO GPU0"),
    ("openvino-npu", "OpenVINO NPU"),
]
COMPILED_MODEL_PATTERN = re.compile(
    r"Compiled (?P<model>\S+) (?:(?:shape (?P<shape>\([^)]*\)))|(?P<dynamic>dynamic shape)) in (?P<seconds>\d+(?:\.\d+)?)s"
)
ANSI_PATTERN = re.compile(r"\x1b\[[0-9;]*m")


@dataclass(frozen=True)
class Resolution:
    width: int
    height: int

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class Backend:
    name: str
    kind: str
    device_arg: str | None


def parse_resolution(value: str) -> Resolution:
    parts = value.lower().split("x", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid resolution: {value}")
    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid resolution: {value}") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"Resolution must be positive: {value}")
    return Resolution(width=width, height=height)


def parse_backend(value: str) -> Backend:
    normalized = value.strip().lower()
    if normalized == "onnxruntime":
        return Backend(name="onnxruntime", kind="onnxruntime", device_arg=None)
    if normalized == "openvino-cpu":
        return Backend(name="openvino-cpu", kind="openvino", device_arg="cpu")
    if normalized == "openvino-gpu0":
        return Backend(name="openvino-gpu0", kind="openvino", device_arg="gpu0")
    if normalized == "openvino-npu":
        return Backend(name="openvino-npu", kind="openvino", device_arg="npu")
    raise argparse.ArgumentTypeError(f"Unsupported backend: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark OCR service latency across RapidOCR backends and input resolutions."
    )
    parser.add_argument(
        "--backend",
        action="append",
        type=parse_backend,
        default=None,
        help="Backend to test. Repeatable. Choices: onnxruntime, openvino-cpu, openvino-gpu0, openvino-npu.",
    )
    parser.add_argument(
        "--resolution",
        action="append",
        type=parse_resolution,
        default=None,
        help="Input resolution, for example 1920x1080. Repeatable.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--base-port", type=int, default=18080)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    parser.add_argument(
        "--openvino-cache-root",
        type=Path,
        default=None,
        help="Root directory for per-backend OpenVINO CACHE_DIR values. Defaults to <tmp-dir>/openvino_cache.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_TMP_DIR / "results.json",
    )
    parser.add_argument("--output-md", type=Path, default=None)
    return parser.parse_args()


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf",
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "calibri.ttf",
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def create_benchmark_image(path: Path, resolution: Resolution) -> None:
    width, height = resolution.width, resolution.height
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    margin = max(16, min(width, height) // 24)
    font_size = max(18, min(width, height) // 18)
    small_font_size = max(14, int(font_size * 0.72))
    font = load_font(font_size)
    small_font = load_font(small_font_size)

    draw.rectangle((margin, margin, width - margin, height - margin), outline=(30, 30, 30), width=3)
    header = "OCR latency benchmark"
    subheader = f"Resolution {resolution.label}"
    draw.text((margin * 2, margin * 2), header, fill=(0, 0, 0), font=font)
    draw.text((margin * 2, margin * 2 + font_size * 1.4), subheader, fill=(0, 0, 0), font=small_font)

    rows = [
        "The quick brown fox jumps over the lazy dog 0123456789.",
        "Backend comparison: ONNX Runtime, OpenVINO CPU, OpenVINO GPU.0.",
        "This synthetic page keeps content stable across resolutions.",
        "Latency includes upload, decode, OCR inference, and JSON response.",
    ]
    y = int(margin * 3.5 + font_size * 2)
    line_step = int(small_font_size * 1.8)
    block_gap = int(small_font_size * 0.8)
    block = 0
    while y + line_step * len(rows) < height - margin * 2:
        x = margin * 2
        draw.rectangle(
            (x - margin // 3, y - margin // 3, width - margin * 2, y + line_step * len(rows)),
            outline=(210, 210, 210),
            width=1,
        )
        for row_id, row in enumerate(rows):
            draw.text((x, y + row_id * line_step), f"{block + 1}.{row_id + 1} {row}", fill=(0, 0, 0), font=small_font)
        y += line_step * len(rows) + block_gap
        block += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def ensure_inputs(input_dir: Path, resolutions: list[Resolution]) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for resolution in resolutions:
        path = input_dir / f"synthetic_{resolution.label}.png"
        create_benchmark_image(path, resolution)
        images[resolution.label] = path
    return images


def build_server_command(repo_root: Path, backend: Backend, host: str, port: int) -> list[str]:
    if backend.kind == "openvino":
        if backend.device_arg is None:
            raise ValueError("OpenVINO backend requires a device argument")
        return [
            sys.executable,
            str(repo_root / "server.py"),
            "--device",
            backend.device_arg,
            "--host",
            host,
            "--port",
            str(port),
        ]

    if backend.kind == "onnxruntime":
        onnx_server = repo_root / "scripts" / "benchmark_onnx_server.py"
        return [sys.executable, str(onnx_server), "--host", host, "--port", str(port)]

    raise ValueError(f"Unsupported backend kind: {backend.kind}")


def resolve_openvino_cache_root(args: argparse.Namespace) -> Path:
    return args.openvino_cache_root or args.tmp_dir / "openvino_cache"


def build_backend_env(backend: Backend, args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if backend.kind == "openvino":
        for key, value in OPENVINO_ENV_DEFAULTS.items():
            env.setdefault(key, value)
        cache_dir = resolve_openvino_cache_root(args) / backend.name
        env["OCR_OPENVINO_CACHE_DIR"] = str(cache_dir.resolve())
    return env


def openvino_env_snapshot(backend: Backend, env: dict[str, str]) -> dict[str, str]:
    if backend.kind != "openvino":
        return {}
    return {key: env.get(key, "") for key in OPENVINO_ENV_KEYS}


def post_image(url: str, image_path: Path, timeout: float) -> tuple[float, dict[str, Any]]:
    boundary = "----ocr-benchmark-boundary"
    image_bytes = image_path.read_bytes()
    body = b"".join(
        [
            f"--{boundary}\r\n".encode("ascii"),
            f'Content-Disposition: form-data; name="file"; filename="{image_path.name}"\r\n'.encode("ascii"),
            b"Content-Type: image/png\r\n\r\n",
            image_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("ascii"),
        ]
    )
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
        status = response.status
    elapsed_ms = (time.perf_counter() - start) * 1000
    if status != 200:
        raise RuntimeError(f"Unexpected HTTP status {status}")
    return elapsed_ms, json.loads(raw.decode("utf-8"))


def wait_for_server(host: str, port: int, timeout: float, process: subprocess.Popen[bytes]) -> None:
    url = f"http://{host}:{port}/openapi.json"
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError) as exc:
            last_error = exc
        time.sleep(1.0)
    raise TimeoutError(f"Server did not become ready within {timeout:.0f}s: {last_error}")


def terminate_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=15)


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * ratio) - 1)
    return ordered[index]


def summarize_latencies(latencies: list[float]) -> dict[str, float]:
    return {
        "min_ms": min(latencies),
        "mean_ms": statistics.fmean(latencies),
        "median_ms": statistics.median(latencies),
        "p90_ms": percentile(latencies, 0.90),
        "max_ms": max(latencies),
    }


def tail_text(path: Path, max_chars: int = 4000) -> str:
    if not path.exists():
        return ""
    data = path.read_text(encoding="utf-8", errors="replace")
    return ANSI_PATTERN.sub("", data[-max_chars:])


def parse_compile_events(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    data = log_path.read_text(encoding="utf-8", errors="replace")
    events: list[dict[str, Any]] = []
    for line in data.splitlines():
        match = COMPILED_MODEL_PATTERN.search(line)
        if match is None:
            continue
        events.append(
            {
                "model": match.group("model"),
                "shape": match.group("shape") or "dynamic",
                "seconds": float(match.group("seconds")),
            }
        )
    return events


def summarize_compile_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    by_model: dict[str, dict[str, float | int]] = {}
    total_seconds = 0.0
    for event in events:
        seconds = float(event["seconds"])
        total_seconds += seconds
        model_summary = by_model.setdefault(
            str(event["model"]),
            {"count": 0, "total_s": 0.0, "max_s": 0.0},
        )
        model_summary["count"] = int(model_summary["count"]) + 1
        model_summary["total_s"] = float(model_summary["total_s"]) + seconds
        model_summary["max_s"] = max(float(model_summary["max_s"]), seconds)
    return {"count": len(events), "total_s": total_seconds, "by_model": by_model}


def median_for(backend_result: dict[str, Any], resolution: str) -> float | None:
    for row in backend_result.get("rows", []):
        if row["resolution"] == resolution:
            return row["summary"]["median_ms"]
    return None


def text_count_for(backend_result: dict[str, Any], resolution: str) -> str | None:
    for row in backend_result.get("rows", []):
        if row["resolution"] == resolution:
            if row["text_count_min"] == row["text_count_max"]:
                return str(row["text_count_min"])
            return f"{row['text_count_min']}-{row['text_count_max']}"
    return None


def format_optional_ms(value: float | None) -> str:
    return "" if value is None else f"{value:.1f}"


def format_optional_ratio(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}x"


def render_summary(result: dict[str, Any]) -> list[str]:
    backend_results = {
        item["backend"]: item
        for item in result["backend_results"]
        if "error" not in item
    }
    onnx = backend_results.get("onnxruntime")
    openvino_cpu = backend_results.get("openvino-cpu")
    openvino_gpu0 = backend_results.get("openvino-gpu0")
    openvino_npu = backend_results.get("openvino-npu")
    header_cells = ["Resolution"]
    header_cells.extend(f"{label} median ms" for _, label in SUMMARY_BACKENDS)
    header_cells.extend(["Fastest median", "ONNX / fastest", "Text counts"])
    alignment = ["---", *["---:" for _ in SUMMARY_BACKENDS], "---", "---:", "---"]
    lines = [
        "## Summary",
        "",
        "| " + " | ".join(header_cells) + " |",
        "| " + " | ".join(alignment) + " |",
    ]

    cpu_speedups: list[float] = []
    gpu_vs_cpu: list[float] = []
    npu_vs_cpu: list[float] = []
    npu_vs_gpu: list[float] = []
    text_count_mismatches = 0
    for resolution in result["resolutions"]:
        medians = {
            "onnxruntime": median_for(onnx, resolution) if onnx else None,
            "openvino-cpu": median_for(openvino_cpu, resolution) if openvino_cpu else None,
            "openvino-gpu0": median_for(openvino_gpu0, resolution) if openvino_gpu0 else None,
            "openvino-npu": median_for(openvino_npu, resolution) if openvino_npu else None,
        }
        onnx_median = medians["onnxruntime"]
        cpu_median = medians["openvino-cpu"]
        gpu_median = medians["openvino-gpu0"]
        npu_median = medians["openvino-npu"]
        candidates = {name: medians[name] for name, _ in SUMMARY_BACKENDS}
        available = {name: value for name, value in candidates.items() if value is not None}
        fastest_name = ""
        fastest_median = None
        if available:
            fastest_name, fastest_median = min(available.items(), key=lambda item: item[1])

        if onnx_median is not None and cpu_median is not None:
            cpu_speedups.append(onnx_median / cpu_median)
        if gpu_median is not None and cpu_median is not None:
            gpu_vs_cpu.append(cpu_median / gpu_median)
        if npu_median is not None and cpu_median is not None:
            npu_vs_cpu.append(cpu_median / npu_median)
        if npu_median is not None and gpu_median is not None:
            npu_vs_gpu.append(gpu_median / npu_median)

        counts = [
            text_count_for(onnx, resolution) if onnx else None,
            text_count_for(openvino_cpu, resolution) if openvino_cpu else None,
            text_count_for(openvino_gpu0, resolution) if openvino_gpu0 else None,
            text_count_for(openvino_npu, resolution) if openvino_npu else None,
        ]
        visible_counts = [count for count in counts if count is not None]
        if len(set(visible_counts)) > 1:
            text_count_mismatches += 1
        text_counts = " / ".join(visible_counts)
        fastest = "" if fastest_median is None else f"{fastest_name} {fastest_median:.1f}"
        onnx_to_fastest = (
            onnx_median / fastest_median
            if onnx_median is not None and fastest_median is not None
            else None
        )
        row_cells = [resolution]
        row_cells.extend(format_optional_ms(medians[name]) for name, _ in SUMMARY_BACKENDS)
        row_cells.extend([fastest, format_optional_ratio(onnx_to_fastest), text_counts])
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.append("")
    observations: list[str] = []
    if cpu_speedups:
        observations.append(
            "OpenVINO CPU median latency was {low:.2f}x to {high:.2f}x faster than ONNX Runtime in this run.".format(
                low=min(cpu_speedups),
                high=max(cpu_speedups),
            )
        )
    if gpu_vs_cpu:
        observations.append(
            "OpenVINO GPU0 versus OpenVINO CPU ranged from {low:.2f}x to {high:.2f}x by median latency; values above 1.0x mean GPU0 was faster.".format(
                low=min(gpu_vs_cpu),
                high=max(gpu_vs_cpu),
            )
        )
    if npu_vs_cpu:
        observations.append(
            "OpenVINO NPU versus OpenVINO CPU ranged from {low:.2f}x to {high:.2f}x by median latency; values above 1.0x mean NPU was faster.".format(
                low=min(npu_vs_cpu),
                high=max(npu_vs_cpu),
            )
        )
    if npu_vs_gpu:
        observations.append(
            "OpenVINO NPU versus OpenVINO GPU0 ranged from {low:.2f}x to {high:.2f}x by median latency; values above 1.0x mean NPU was faster.".format(
                low=min(npu_vs_gpu),
                high=max(npu_vs_gpu),
            )
        )
    if text_count_mismatches:
        observations.append(
            "Recognized text counts differed for {count} resolution(s), so this is a service-behavior benchmark on identical inputs rather than an isolated identical-crop model benchmark.".format(
                count=text_count_mismatches,
            )
        )
    lines.extend(f"- {observation}" for observation in observations)
    lines.append("")
    return lines


def append_openvino_details(lines: list[str], backend_result: dict[str, Any]) -> None:
    if backend_result.get("openvino_env"):
        lines.append("- OpenVINO environment:")
        for key, value in backend_result["openvino_env"].items():
            lines.append(f"  - {key}: `{value}`")

    compile_summary = backend_result.get("compile_summary", {})
    if not compile_summary.get("count"):
        lines.append("")
        return

    lines.extend(
        [
            "",
            f"- OpenVINO compile events: {compile_summary['count']} totaling {compile_summary['total_s']:.3f} s",
            "",
            "| Model | Compile events | Total compile s | Max compile s |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for model, model_summary in compile_summary["by_model"].items():
        lines.append(
            "| {model} | {count} | {total:.3f} | {max_s:.3f} |".format(
                model=model,
                count=model_summary["count"],
                total=model_summary["total_s"],
                max_s=model_summary["max_s"],
            )
        )
    lines.append("")


def benchmark_backend(
    repo_root: Path,
    backend: Backend,
    backend_id: int,
    images: dict[str, Path],
    args: argparse.Namespace,
) -> dict[str, Any]:
    port = args.base_port + backend_id
    log_path = args.tmp_dir / "logs" / f"{backend.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = build_backend_env(backend, args)
    openvino_env = openvino_env_snapshot(backend, env)
    command = build_server_command(repo_root, backend, args.host, port)
    started_at = time.perf_counter()
    startup_ms: float | None = None

    with log_path.open("wb") as log_file:
        process = subprocess.Popen(
            command,
            cwd=repo_root,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server(args.host, port, args.startup_timeout, process)
            startup_ms = (time.perf_counter() - started_at) * 1000
            rows: list[dict[str, Any]] = []
            for label, image_path in images.items():
                url = f"http://{args.host}:{port}/ocr"
                warmup_latencies = []
                for _ in range(args.warmup):
                    elapsed_ms, _ = post_image(url, image_path, args.request_timeout)
                    warmup_latencies.append(elapsed_ms)

                latencies = []
                text_counts = []
                for _ in range(args.runs):
                    elapsed_ms, payload = post_image(url, image_path, args.request_timeout)
                    latencies.append(elapsed_ms)
                    text_counts.append(len(payload.get("texts", [])))

                rows.append(
                    {
                        "resolution": label,
                        "image_path": str(image_path),
                        "image_bytes": image_path.stat().st_size,
                        "warmup_latencies_ms": warmup_latencies,
                        "latencies_ms": latencies,
                        "text_count_min": min(text_counts) if text_counts else 0,
                        "text_count_max": max(text_counts) if text_counts else 0,
                        "summary": summarize_latencies(latencies),
                    }
                )
            compile_events = parse_compile_events(log_path)
            return {
                "backend": backend.name,
                "kind": backend.kind,
                "device_arg": backend.device_arg,
                "port": port,
                "command": command,
                "openvino_env": openvino_env,
                "startup_ms": startup_ms,
                "log_path": str(log_path),
                "compile_events": compile_events,
                "compile_summary": summarize_compile_events(compile_events),
                "rows": rows,
            }
        except Exception as exc:
            compile_events = parse_compile_events(log_path)
            return {
                "backend": backend.name,
                "kind": backend.kind,
                "device_arg": backend.device_arg,
                "port": port,
                "command": command,
                "openvino_env": openvino_env,
                "log_path": str(log_path),
                "startup_ms": startup_ms,
                "compile_events": compile_events,
                "compile_summary": summarize_compile_events(compile_events),
                "error": repr(exc),
                "log_tail": tail_text(log_path),
            }
        finally:
            terminate_process(process)


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# OCR Backend Latency Benchmark",
        "",
        f"- Generated at: `{result['generated_at']}`",
        f"- Command: `{' '.join(result['command_line'])}`",
        f"- Temporary directory: `{result['tmp_dir']}`",
        f"- OpenVINO cache root: `{result['openvino_cache_root']}`",
        f"- Warmup requests per resolution: {result['warmup']}",
        f"- Measured requests per resolution: {result['runs']}",
        "- Measurement scope: end-to-end HTTP `POST /ocr` latency, including upload, image decode, OCR inference, and JSON response.",
        "- Input images: synthetic PNG pages generated by this script.",
        "",
        "## Environment",
        "",
    ]
    for key, value in result["environment"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.extend(render_summary(result))

    for backend_result in result["backend_results"]:
        lines.append(f"## {backend_result['backend']}")
        lines.append("")
        if "error" in backend_result:
            lines.extend(
                [
                    f"- Status: failed",
                    f"- Error: `{backend_result['error']}`",
                    f"- Log: `{backend_result.get('log_path', '')}`",
                ]
            )
            if backend_result.get("startup_ms") is not None:
                lines.append(f"- Startup time before failure: {backend_result['startup_ms']:.1f} ms")
            append_openvino_details(lines, backend_result)
            if backend_result.get("log_tail"):
                lines.extend(
                    [
                        "- Log tail:",
                        "",
                        "```text",
                        backend_result["log_tail"],
                        "```",
                        "",
                    ]
                )
            continue

        lines.extend(
            [
                f"- Startup time: {backend_result['startup_ms']:.1f} ms",
                f"- Log: `{backend_result['log_path']}`",
            ]
        )
        append_openvino_details(lines, backend_result)
        lines.extend(
            [
                "| Resolution | Mean ms | Median ms | P90 ms | Min ms | Max ms | Text count | Image KB |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in backend_result["rows"]:
            summary = row["summary"]
            text_count = (
                str(row["text_count_min"])
                if row["text_count_min"] == row["text_count_max"]
                else f"{row['text_count_min']}-{row['text_count_max']}"
            )
            lines.append(
                "| {resolution} | {mean:.1f} | {median:.1f} | {p90:.1f} | {min_ms:.1f} | {max_ms:.1f} | {text_count} | {image_kb:.1f} |".format(
                    resolution=row["resolution"],
                    mean=summary["mean_ms"],
                    median=summary["median_ms"],
                    p90=summary["p90_ms"],
                    min_ms=summary["min_ms"],
                    max_ms=summary["max_ms"],
                    text_count=text_count,
                    image_kb=row["image_bytes"] / 1024,
                )
            )
        lines.append("")

    lines.extend(
        [
            "## Notes",
            "",
            "- ONNX Runtime uses the providers exposed by the installed `onnxruntime` package; install it in the current project environment before running the ONNX backend.",
            "- OpenVINO CPU, GPU0, and NPU runs use the repository `server.py` entry point.",
            "- OpenVINO NPU uses static bucketed shapes and may spend request time compiling each new prepared shape unless its cache has already been populated.",
            "- The ONNX Runtime run uses `scripts/benchmark_onnx_server.py`, a same-interface FastAPI server, because `server.py` does not expose a backend switch.",
            "- Raw latency samples are available in the JSON output.",
            "",
        ]
    )
    return "\n".join(lines)


def collect_environment(repo_root: Path) -> dict[str, str]:
    environment = {
        "python": sys.version.replace("\n", " "),
        "executable": sys.executable,
        "platform": sys.platform,
        "repo_root": str(repo_root),
    }
    try:
        import onnxruntime as ort

        environment["onnxruntime_version"] = ort.__version__
        environment["onnxruntime_providers"] = ", ".join(ort.get_available_providers())
    except Exception as exc:
        environment["onnxruntime_error"] = repr(exc)

    try:
        from openvino import Core

        core = Core()
        environment["openvino_devices"] = ", ".join(core.available_devices)
        for device in core.available_devices:
            try:
                environment[f"openvino_{device}_name"] = core.get_property(device, "FULL_DEVICE_NAME")
            except Exception:
                pass
    except Exception as exc:
        environment["openvino_error"] = repr(exc)
    return environment


def main() -> None:
    args = parse_args()
    repo_root = Path.cwd()
    backends = args.backend or [parse_backend(value) for value in DEFAULT_BACKENDS]
    resolutions = args.resolution or [parse_resolution(value) for value in DEFAULT_RESOLUTIONS]
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    images = ensure_inputs(args.tmp_dir / "inputs", resolutions)

    result: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command_line": sys.argv,
        "tmp_dir": str(args.tmp_dir),
        "openvino_cache_root": str(resolve_openvino_cache_root(args)),
        "warmup": args.warmup,
        "runs": args.runs,
        "resolutions": [resolution.label for resolution in resolutions],
        "environment": collect_environment(repo_root),
        "backend_results": [],
    }

    for backend_id, backend in enumerate(backends):
        print(f"Benchmarking {backend.name}...", flush=True)
        result["backend_results"].append(benchmark_backend(repo_root, backend, backend_id, images, args))

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote JSON results to {args.output_json}", flush=True)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown(result), encoding="utf-8")
        print(f"Wrote Markdown results to {args.output_md}", flush=True)

    failed = [item["backend"] for item in result["backend_results"] if "error" in item]
    if failed:
        raise SystemExit(f"Benchmark failed for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
