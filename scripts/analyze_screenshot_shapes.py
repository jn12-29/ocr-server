from __future__ import annotations

import argparse
import csv
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ShapeRecord:
    path: Path
    width: int
    height: int
    global_width: int
    global_height: int
    padded_width: int
    padded_height: int
    det_shape: tuple[int, int, int, int]

    @property
    def raw_size(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def global_size(self) -> str:
        return f"{self.global_width}x{self.global_height}"

    @property
    def padded_size(self) -> str:
        return f"{self.padded_width}x{self.padded_height}"

    @property
    def orientation(self) -> str:
        if self.width > self.height:
            return "landscape"
        if self.height > self.width:
            return "portrait"
        return "square"

    @property
    def raw_aspect(self) -> float:
        return self.width / self.height

    @property
    def det_aspect(self) -> float:
        return self.det_shape[3] / self.det_shape[2]


def round_to_32(value: float) -> int:
    return int(round(value / 32) * 32)


def resize_image_within_bounds_shape(
    width: int, height: int, min_side_len: int = 30, max_side_len: int = 2000
) -> tuple[int, int]:
    width, height = reduce_max_side_shape(width, height, max_side_len)
    width, height = increase_min_side_shape(width, height, min_side_len)
    return width, height


def reduce_max_side_shape(
    width: int, height: int, max_side_len: int
) -> tuple[int, int]:
    if max(height, width) <= max_side_len:
        return width, height

    ratio = max_side_len / max(height, width)
    resized_height = round_to_32(int(height * ratio))
    resized_width = round_to_32(int(width * ratio))
    return resized_width, resized_height


def increase_min_side_shape(
    width: int, height: int, min_side_len: int
) -> tuple[int, int]:
    if min(height, width) >= min_side_len:
        return width, height

    ratio = min_side_len / min(height, width)
    resized_height = round_to_32(int(height * ratio))
    resized_width = round_to_32(int(width * ratio))
    return resized_width, resized_height


def apply_vertical_padding_shape(
    width: int, height: int, width_height_ratio: float = 8, min_height: int = 30
) -> tuple[int, int]:
    use_limit_ratio = False if width_height_ratio == -1 else width / height > width_height_ratio
    if height > min_height and not use_limit_ratio:
        return width, height

    new_height = max(int(width / width_height_ratio), min_height) * 2
    padding_height = int(abs(new_height - height) / 2)
    return width, height + padding_height * 2


def det_preprocess_shape(
    width: int, height: int, limit_side_len: int = 736, limit_type: str = "min"
) -> tuple[int, int, int, int]:
    if limit_type == "max":
        ratio = limit_side_len / max(height, width) if max(height, width) > limit_side_len else 1.0
    else:
        ratio = limit_side_len / min(height, width) if min(height, width) < limit_side_len else 1.0

    resized_height = round_to_32(int(height * ratio))
    resized_width = round_to_32(int(width * ratio))
    return (1, 3, resized_height, resized_width)


def iter_image_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def collect_records(root: Path) -> tuple[list[ShapeRecord], list[tuple[Path, str]]]:
    records: list[ShapeRecord] = []
    errors: list[tuple[Path, str]] = []
    for path in iter_image_files(root):
        try:
            with Image.open(path) as image:
                width, height = image.size
        except (OSError, UnidentifiedImageError) as exc:
            errors.append((path, type(exc).__name__))
            continue

        global_width, global_height = resize_image_within_bounds_shape(width, height)
        padded_width, padded_height = apply_vertical_padding_shape(global_width, global_height)
        det_shape = det_preprocess_shape(padded_width, padded_height)
        records.append(
            ShapeRecord(
                path=path,
                width=width,
                height=height,
                global_width=global_width,
                global_height=global_height,
                padded_width=padded_width,
                padded_height=padded_height,
                det_shape=det_shape,
            )
        )
    return records, errors


def aspect_bucket(aspect: float) -> str:
    if aspect < 0.75:
        return "<0.75 portrait"
    if aspect < 1.0:
        return "0.75-1.0 portrait"
    if aspect < 1.34:
        return "1.0-1.34 near square"
    if aspect < 1.9:
        return "1.34-1.9 normal landscape"
    if aspect < 3.0:
        return "1.9-3.0 wide"
    if aspect < 5.0:
        return "3.0-5.0 strip"
    return ">=5.0 very wide strip"


def counter_table(counter: Counter, limit: int | None = None) -> list[str]:
    rows = []
    for key, count in counter.most_common(limit):
        rows.append(f"| `{key}` | {count} |")
    return rows


def build_markdown(records: list[ShapeRecord], errors: list[tuple[Path, str]], root: Path, top: int) -> str:
    total = len(records)
    unique_raw = len({(record.width, record.height) for record in records})
    shape_counts = Counter(record.det_shape for record in records)
    orientation_counts = Counter(record.orientation for record in records)
    raw_aspect_counts = Counter(aspect_bucket(record.raw_aspect) for record in records)
    det_aspect_counts = Counter(aspect_bucket(record.det_aspect) for record in records)
    det_height_counts = Counter(record.det_shape[2] for record in records)
    det_width_counts = Counter(record.det_shape[3] for record in records)
    width_gt_4096 = sum(count for width, count in det_width_counts.items() if width > 4096)
    width_gt_5000 = sum(count for width, count in det_width_counts.items() if width > 5000)
    max_width = max(det_width_counts, default=0)

    lines = [
        "# Screenshot Shape Distribution",
        "",
        f"- Root: `{root}`",
        f"- Readable images: {total}",
        f"- Unreadable images: {len(errors)}",
            f"- Unique raw sizes: {unique_raw}",
            f"- Unique Det shapes: {len(shape_counts)}",
            f"- Det width > 4096: {width_gt_4096}",
            f"- Det width > 5000: {width_gt_5000}",
            f"- Max Det width: {max_width}",
            "",
        "## Coverage",
        "",
        "| Exact Det shapes | Covered images | Coverage |",
        "| ---: | ---: | ---: |",
    ]

    for k in [5, 10, 15, 20, 30, 40, 60]:
        covered = sum(count for _, count in shape_counts.most_common(k))
        if total:
            lines.append(f"| {k} | {covered}/{total} | {covered / total:.1%} |")

    lines.extend(
        [
            "",
            "## Top Exact Det Shapes",
            "",
            "| Shape | Count |",
            "| --- | ---: |",
            *counter_table(shape_counts, top),
            "",
            "## Orientation",
            "",
            "| Orientation | Count |",
            "| --- | ---: |",
            *counter_table(orientation_counts),
            "",
            "## Raw Aspect Buckets",
            "",
            "| Raw aspect bucket | Count |",
            "| --- | ---: |",
            *counter_table(raw_aspect_counts),
            "",
            "## Det Aspect Buckets",
            "",
            "| Det aspect bucket | Count |",
            "| --- | ---: |",
            *counter_table(det_aspect_counts),
            "",
            "## Det Height Distribution",
            "",
            "| Det height | Count |",
            "| ---: | ---: |",
            *counter_table(det_height_counts),
            "",
            "## Top Det Widths",
            "",
            "| Det width | Count |",
            "| ---: | ---: |",
            *counter_table(det_width_counts, top),
        ]
    )

    if records:
        lines.extend(["", "## Top Shape Examples", ""])
        lines.extend(["| Shape | Count | Example raw sizes |", "| --- | ---: | --- |"])
        by_shape: dict[tuple[int, int, int, int], list[ShapeRecord]] = defaultdict(list)
        for record in records:
            by_shape[record.det_shape].append(record)
        for shape, count in shape_counts.most_common(top):
            examples = []
            for record in by_shape[shape]:
                raw_size = record.raw_size
                if raw_size not in examples:
                    examples.append(raw_size)
                if len(examples) == 3:
                    break
            lines.append(f"| `{shape}` | {count} | {', '.join(examples)} |")

    if errors:
        lines.extend(["", "## Errors", "", "| Error | Count |", "| --- | ---: |"])
        lines.extend(counter_table(Counter(error for _, error in errors)))

    return "\n".join(lines) + "\n"


def write_details_csv(records: list[ShapeRecord], root: Path, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "relative_path",
                "raw_width",
                "raw_height",
                "global_width",
                "global_height",
                "padded_width",
                "padded_height",
                "det_n",
                "det_c",
                "det_h",
                "det_w",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.path.relative_to(root),
                    record.width,
                    record.height,
                    record.global_width,
                    record.global_height,
                    record.padded_width,
                    record.padded_height,
                    *record.det_shape,
                ]
            )


def parse_args() -> argparse.Namespace:
    default_root = Path(os.environ.get("USERPROFILE", "")) / "Pictures" / "Screenshots"
    parser = argparse.ArgumentParser(description="Analyze screenshot sizes and RapidOCR Det shapes.")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--details-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records, errors = collect_records(args.root)
    markdown = build_markdown(records, errors, args.root, args.top)
    if args.output is None:
        print(markdown)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
    if args.details_csv is not None:
        write_details_csv(records, args.root, args.details_csv)


if __name__ == "__main__":
    main()
