
"""Batch-process document images and record per-image timings."""

import argparse
import csv
import time
from pathlib import Path

import cv2

from .pipeline import scan


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def process_batch(input_dir, output_dir, csv_path, use_scratch=False):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    csv_path = Path(csv_path)

    # Validate input directory
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Find supported image files
    images = sorted(
        p for p in input_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not images:
        print(f"No input images found in {input_dir}")
        return

    records = []

    # Process each image
    for image_path in images:
        start = time.perf_counter()

        try:
            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError("Could not read image")

            result = scan(image, use_scratch=use_scratch)

            output_path = output_dir / f"{image_path.stem}_scan.png"

            if not cv2.imwrite(str(output_path), result["binary"]):
                raise IOError("Could not save output image")

            elapsed = time.perf_counter() - start

            records.append({
                "image": image_path.name,
                "status": "success",
                "time_seconds": round(elapsed, 6),
                "output": str(output_path),
                "error": ""
            })

            print(f"Processed {image_path.name}: {elapsed:.4f}s")

        except Exception as error:
            elapsed = time.perf_counter() - start

            records.append({
                "image": image_path.name,
                "status": "failed",
                "time_seconds": round(elapsed, 6),
                "output": "",
                "error": str(error)
            })

            print(f"Failed {image_path.name}: {error}")

    # Write timing report
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "status",
                "time_seconds",
                "output",
                "error"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    # Print summary
    successful = sum(
        record["status"] == "success"
        for record in records
    )

    print("\nBatch processing complete.")
    print(f"Total images: {len(records)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(records) - successful}")
    print(f"Timing report: {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch-process document images."
    )

    parser.add_argument(
        "--input",
        default="data/synthetic"
    )

    parser.add_argument(
        "--output",
        default="results/batch"
    )

    parser.add_argument(
        "--csv",
        default="results/batch_timings.csv"
    )

    parser.add_argument(
        "--scratch",
        action="store_true"
    )

    args = parser.parse_args()

    process_batch(
        args.input,
        args.output,
        args.csv,
        args.scratch
    )


if __name__ == "__main__":
    main()
