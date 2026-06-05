from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

from analyze_screenshot_shapes import collect_records


HEIGHT_BUCKETS = [512, 736, 1024, 1280, 1536, 1984]
WIDTH_BUCKETS_4096 = [768, 1024, 1280, 1536, 1984, 2560, 3072, 4096]
WIDTH_BUCKETS_6144 = [768, 1024, 1280, 1536, 1984, 2560, 3072, 4096, 6144]


def ceil_to(value: int, choices: list[int]) -> int | None:
    for choice in choices:
        if value <= choice:
            return choice
    return None


def round_to_32(value: float) -> int:
    return int(round(value / 32) * 32)


def map_det_shape(
    shape: tuple[int, int, int, int],
    height_buckets: list[int],
    width_buckets: list[int],
    max_width: int | None,
) -> tuple[tuple[int, int, int, int] | None, bool]:
    _, _, height, width = shape
    downscaled = False

    if max_width is not None and width > max_width:
        scale = max_width / width
        height = max(32, round_to_32(height * scale))
        width = max_width
        downscaled = True

    bucket_height = ceil_to(height, height_buckets)
    bucket_width = ceil_to(width, width_buckets)
    if bucket_height is None or bucket_width is None:
        return None, downscaled

    return (1, 3, bucket_height, bucket_width), downscaled


def summarize(
    name: str,
    shapes: list[tuple[int, int, int, int]],
    height_buckets: list[int],
    width_buckets: list[int],
    max_width: int | None,
) -> list[str]:
    bucket_counts: Counter[tuple[int, int, int, int] | None] = Counter()
    downscaled_count = 0
    source_pixels = 0
    bucket_pixels = 0

    for shape in shapes:
        _, _, height, width = shape
        source_pixels += height * width
        bucket, downscaled = map_det_shape(shape, height_buckets, width_buckets, max_width)
        bucket_counts[bucket] += 1
        if downscaled:
            downscaled_count += 1
        if bucket is not None:
            bucket_pixels += bucket[2] * bucket[3]

    miss_count = bucket_counts.pop(None, 0)
    lines = [
        f"## {name}",
        "",
        f"- Buckets used: {len(bucket_counts)}",
        f"- Covered: {len(shapes) - miss_count}/{len(shapes)}",
        f"- Misses: {miss_count}",
        f"- Downscaled: {downscaled_count}",
        f"- Pixel cost vs current Det input: {bucket_pixels / source_pixels:.2f}x",
        "",
        "| Bucket | Count |",
        "| --- | ---: |",
    ]

    for bucket, count in bucket_counts.most_common(20):
        lines.append(f"| `{bucket}` | {count} |")
    lines.append("")
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate Det bucket policies for screenshot shapes.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Pictures" / "Screenshots",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records, errors = collect_records(args.root)
    shapes = [record.det_shape for record in records]

    lines = [
        "# Det Bucket Policy Simulation",
        "",
        f"- Root: `{args.root}`",
        f"- Readable images: {len(records)}",
        f"- Unreadable images: {len(errors)}",
        f"- Unique exact Det shapes: {len(set(shapes))}",
        "",
    ]

    lines.extend(
        summarize(
            "Representative buckets, no width cap",
            shapes,
            HEIGHT_BUCKETS,
            WIDTH_BUCKETS_6144,
            max_width=None,
        )
    )
    lines.extend(
        summarize(
            "Representative buckets, max width 4096",
            shapes,
            HEIGHT_BUCKETS,
            WIDTH_BUCKETS_4096,
            max_width=4096,
        )
    )
    lines.extend(
        summarize(
            "Representative buckets, max width 3072",
            shapes,
            HEIGHT_BUCKETS,
            WIDTH_BUCKETS_4096[:-1],
            max_width=3072,
        )
    )

    text = "\n".join(lines)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

