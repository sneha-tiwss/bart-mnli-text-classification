"""Command-line interface for BART-MNLI zero-shot text classification."""

import argparse
import math
import sys
from collections.abc import Sequence
from numbers import Real

from text_classifier.classifier import (
    InferenceError,
    ModelLoadError,
    ZeroShotTextClassifier,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Classify customer review text with a zero-shot BART-MNLI model.",
    )
    parser.add_argument("--text", help="Customer review text to classify.")
    parser.add_argument(
        "--labels",
        nargs="+",
        help="Two or more candidate labels, separated by commas or arguments.",
    )
    parser.add_argument(
        "--multi-label",
        action="store_true",
        help="Allow candidate labels to receive independent scores.",
    )
    return parser


def parse_candidate_labels(raw_labels: Sequence[str]) -> list[str]:
    """Flatten comma-separated label arguments and validate basic label input."""
    labels: list[str] = []

    for raw_label in raw_labels:
        for part in raw_label.split(","):
            label = part.strip()
            if not label:
                raise ValueError("Candidate labels must not be empty")
            labels.append(label)

    if len(labels) < 2:
        raise ValueError("At least two candidate labels are required")

    seen: set[str] = set()
    for label in labels:
        if label in seen:
            raise ValueError("Candidate labels must not contain duplicates")
        seen.add(label)

    return labels


def prompt_for_missing_text(text: str | None) -> str:
    """Return text from the argument or prompt until it is non-empty."""
    if text is not None:
        text = text.strip()
        if not text:
            raise ValueError("Text must not be empty")
        return text

    text = input("Customer review text: ").strip()
    if not text:
        raise ValueError("Text must not be empty")
    return text


def prompt_for_missing_labels(raw_labels: Sequence[str] | None) -> list[str]:
    """Parse labels from arguments or prompt for comma-separated labels."""
    if raw_labels is not None:
        return parse_candidate_labels(raw_labels)

    raw_input = input("Candidate labels (comma-separated): ").strip()
    if not raw_input:
        raise ValueError("Candidate labels must not be empty")

    return parse_candidate_labels([raw_input])


def format_result(review: str, result: dict[str, object]) -> str:
    """Validate and format a classification result for terminal output."""
    missing_keys = [
        key for key in ("sequence", "labels", "scores")
        if key not in result
    ]
    if missing_keys:
        raise ValueError(
            "Classifier returned an invalid result: missing "
            + ", ".join(missing_keys)
        )

    sequence = result["sequence"]
    labels = result["labels"]
    scores = result["scores"]

    if not isinstance(sequence, str):
        raise ValueError("Classifier returned an invalid sequence: expected a string")

    if not isinstance(labels, list):
        raise ValueError("Classifier returned invalid labels: expected a list")
    if not labels:
        raise ValueError("Classifier returned invalid labels: list must not be empty")

    if not isinstance(scores, list):
        raise ValueError("Classifier returned invalid scores: expected a list")
    if not scores:
        raise ValueError("Classifier returned invalid scores: list must not be empty")

    if len(labels) != len(scores):
        raise ValueError("Classifier returned mismatched label and score counts")

    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise ValueError(
                "Classifier returned an invalid label: every label must be a non-empty string"
            )

    numeric_scores: list[float] = []
    for score in scores:
        if isinstance(score, bool) or not isinstance(score, Real):
            raise ValueError(
                "Classifier returned an invalid score: every score must be numeric"
            )
        try:
            numeric_score = float(score)
        except (OverflowError, TypeError) as exc:
            raise ValueError(
                "Classifier returned an invalid score: every score must be finite"
            ) from exc
        if not math.isfinite(numeric_score):
            raise ValueError(
                "Classifier returned an invalid score: every score must be finite"
            )
        numeric_scores.append(numeric_score)

    lines = ["Original review:", sequence, "", "Predicted labels:"]
    for label, score in zip(labels, numeric_scores):
        lines.append(f"- {label}: {score:.4f}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the BART-MNLI command-line interface.

    Args:
        argv: Optional argument list. When omitted, arguments come from sys.argv.

    Returns:
        Zero for success and a nonzero exit code for validation or runtime errors.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code == 0:
            return 0
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        text = prompt_for_missing_text(args.text)
        labels = prompt_for_missing_labels(args.labels)

        classifier = ZeroShotTextClassifier()
        result = classifier.classify(
            text,
            labels,
            multi_label=args.multi_label,
        )
        print(format_result(text, result))
        return 0
    except (ModelLoadError, InferenceError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print("\nOperation cancelled by the user.", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
