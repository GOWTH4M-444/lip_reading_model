"""CLI to predict spoken text from a silent (or audio-stripped) video file."""

from __future__ import annotations

import argparse
import json

from lipread.service import LipReadService


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict text from silent video.")
    parser.add_argument("--video", type=str, required=True, help="Path to video file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint.")
    parser.add_argument("--beam-width", type=int, default=10, help="Prefix beam search width.")
    parser.add_argument("--device", type=str, default=None, help="Force cuda or cpu.")
    args = parser.parse_args()

    service = LipReadService()
    out = service.predict_video(
        video_path=args.video,
        checkpoint_path=args.checkpoint,
        beam_width=args.beam_width,
        device_str=args.device,
        include_visuals=False,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
