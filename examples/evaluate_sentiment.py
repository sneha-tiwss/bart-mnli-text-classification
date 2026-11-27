"""Small illustrative sentiment evaluation using BART-MNLI."""

import sys
from typing import Any

from text_classifier.classifier import (
    InferenceError,
    ModelLoadError,
    ZeroShotTextClassifier,
)


CANDIDATE_LABELS = ["Positive", "Negative", "Neutral"]

EVALUATION_DATA = [
    (
        "The camera takes excellent pictures and I am very happy with the purchase.",
        "Positive",
    ),
    (
        "The battery drains quickly and the phone keeps overheating.",
        "Negative",
    ),
    (
        "The package arrived today as scheduled.",
        "Neutral",
    ),
    (
        "The support team was polite and resolved my issue quickly.",
        "Positive",
    ),
    (
        "The screen stopped working after just two days.",
        "Negative",
    ),
    (
        "The phone comes with a charger and a USB cable.",
        "Neutral",
    ),
]


def evaluate_sentiment(
    classifier: ZeroShotTextClassifier,
) -> tuple[int, int, float]:
    """Classify the illustrative reviews and print sentiment evaluation details.

    Args:
        classifier: Initialized zero-shot text classifier.

    Returns:
        A tuple containing correct predictions, total reviews, and accuracy.
    """
    correct = 0
    total = len(EVALUATION_DATA)

    for review, expected_sentiment in EVALUATION_DATA:
        try:
            result: dict[str, Any] = classifier.classify(
                review,
                CANDIDATE_LABELS,
                multi_label=False,
            )

            if "labels" not in result or "scores" not in result:
                raise ValueError("Classifier result is missing labels or scores")

            labels = result["labels"]
            scores = result["scores"]

            if not isinstance(labels, list) or not isinstance(scores, list):
                raise ValueError("Classifier result labels and scores must be lists")
            if not labels or not scores:
                raise ValueError("Classifier result lists must not be empty")
            if len(labels) != len(scores):
                raise ValueError("Classifier result labels and scores must have equal lengths")
        except (InferenceError, TypeError, ValueError) as exc:
            print(
                f"Evaluation stopped: unable to classify review: {exc}",
                file=sys.stderr,
            )
            return correct, total, correct / total if total else 0.0

        predicted_sentiment = result["labels"][0]
        top_score = result["scores"][0]
        matched = predicted_sentiment == expected_sentiment

        if matched:
            correct += 1

        print(f"Review: {review}")
        print(f"Expected: {expected_sentiment}")
        print(f"Predicted: {predicted_sentiment}")
        print(f"Top score: {top_score:.6f}")
        print(f"Match: {'YES' if matched else 'NO'}")
        print()

    accuracy = correct / total if total else 0.0
    print(f"Total correct: {correct}/{total}")
    print(f"Accuracy: {accuracy:.2%}")

    return correct, total, accuracy


def main() -> None:
    """Run the illustrative six-review sentiment evaluation."""
    try:
        classifier = ZeroShotTextClassifier()
    except ModelLoadError as exc:
        print(f"Evaluation stopped: unable to load the model: {exc}", file=sys.stderr)
        return

    evaluate_sentiment(classifier)


if __name__ == "__main__":
    main()
