from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

from .config import PipelineSettings
from .pipeline import AuthenticityPipeline


def _parse_metadata(pairs: list[str]) -> Dict[str, str]:
    metadata: Dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Metadata entries must be key=value, got '{pair}'")
        key, value = pair.split("=", 1)
        metadata[key.strip()] = value.strip()
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Authenticity scoring prototype CLI")
    parser.add_argument(
        "command",
        choices=["build", "score"],
        help="Pipeline action: 'build' reference index or 'score' a query image.",
    )
    parser.add_argument("image", nargs="?", help="Path to the query image for scoring")
    parser.add_argument(
        "--metadata",
        nargs="*",
        default=[],
        help="Optional metadata pairs for the query image, e.g. brand=Nike model=AirMax",
    )
    parser.add_argument(
        "--top-k", type=int, default=5, help="Number of neighbours to retrieve"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to a custom pipeline config in JSON format.",
    )
    args = parser.parse_args()

    settings = PipelineSettings()
    if args.config:
        import json

        with open(args.config, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        settings = PipelineSettings.model_validate(data)

    pipeline = AuthenticityPipeline(settings)

    if args.command == "build":
        pipeline.prepare_reference_library(force_rebuild=True)
        print("Reference index built successfully.")
        return

    if args.command == "score":
        if not args.image:
            raise SystemExit(
                "You must supply an image path when running the 'score' command."
            )
        pipeline.prepare_reference_library()
        metadata = _parse_metadata(args.metadata)
        verdict = pipeline.score_image(Path(args.image), metadata, top_k=args.top_k)
        print(
            f"Authenticity score: {verdict.score:.3f} (threshold {verdict.threshold:.2f})"
        )
        print(f"Decision: {'ORIGINAL' if verdict.is_genuine else 'SUSPECT'}")
        print("Components:")
        print(f"  global_similarity: {verdict.components.global_similarity:.3f}")
        print(f"  segment_similarity: {verdict.components.segment_similarity:.3f}")
        print(
            f"  metadata_text_similarity: {verdict.components.metadata_similarity:.3f}"
        )
        print(f"  novelty_penalty: {verdict.components.novelty_penalty:.3f}")
        if verdict.query_descriptors:
            print("Query descriptors: " + ", ".join(verdict.query_descriptors))
        if verdict.reference_descriptors:
            print("Top match descriptors: " + ", ".join(verdict.reference_descriptors))
        if verdict.segment_matches:
            print("Segment matches (top 3):")
            for match in sorted(
                verdict.segment_matches, key=lambda m: m.score, reverse=True
            )[:3]:
                print(
                    f"    Segment {match.query_index}->{match.reference_index}: score {match.score:.3f}"
                )
        if verdict.top_match:
            print(
                f"Top match: {verdict.top_match.metadata.get('path')} (score {verdict.top_match.score:.3f})"
            )
        print(f"Explanation: {verdict.explanation}")
        return


if __name__ == "__main__":
    main()
