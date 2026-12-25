#!/usr/bin/env python3
"""CLI utility for recording custom sign language data or generating synthetic datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ECHO data collection & synthetic generation.")
    sub = p.add_subparsers(dest="mode", required=True)

    syn = sub.add_parser("synthetic", help="Generate structured synthetic landmark dataset.")
    syn.add_argument("--output_dir", type=str, default="data/processed/asl")
    syn.add_argument("--num_samples", type=int, default=600)
    syn.add_argument("--num_classes", type=int, default=20)

    rec = sub.add_parser("record", help="Record custom sign samples via webcam.")
    rec.add_argument("--label", type=str, required=True, help="Sign gloss label.")
    rec.add_argument("--language", type=str, default="asl", choices=["asl", "isl"])
    rec.add_argument("--output_dir", type=str, default="data/custom")
    rec.add_argument("--frames", type=int, default=45)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "synthetic":
        from echo.data.downloader import generate_synthetic_data

        res = generate_synthetic_data(
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            num_classes=args.num_classes,
        )
        print(f"Synthetic dataset generated: {res}")
    elif args.mode == "record":
        import cv2

        from echo.core.camera import CameraHandler
        from echo.core.landmark_extractor import LandmarkExtractor
        from echo.data.collector import DataCollector

        with LandmarkExtractor() as extractor, CameraHandler() as cam:
            collector = DataCollector(args.output_dir, extractor, language=args.language)
            print(f"Recording '{args.label}' ({args.frames} frames). Press 'q' to abort.")
            collector.start_recording(args.label)
            for _ in range(args.frames):
                frame = cam.read()
                if frame is None:
                    continue
                collector.add_frame(frame)
                annotated = extractor.draw(frame)
                cv2.putText(annotated, f"REC: {args.label}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("ECHO Data Collector", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            meta = collector.stop_recording()
            cv2.destroyAllWindows()
            print(f"Saved: {meta}")


if __name__ == "__main__":
    main()
