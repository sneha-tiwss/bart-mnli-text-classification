"""Small illustrative evaluation of the BART-MNLI text classifier."""

import sys
from typing import Any

from text_classifier.classifier import (
    InferenceError,
    ModelLoadError,
    ZeroShotTextClassifier,
)


CANDIDATE_LABELS = [
    "Battery and Performance",
    "Delivery Issues",
    "Customer Service",
    "Product Quality",
    "Pricing and Offers",
    "Positive Feedback",
]

EVALUATION_DATA = [
    (
        "Battery drains quickly even after a full charge.",
        "Battery and Performance",
    ),
    (
        "My order arrived three days later than the promised delivery date.",
        "Delivery Issues",
    ),
    (
        "The support team was helpful and resolved my issue quickly.",
        "Customer Service",
    ),
    (
        "The phone screen developed a crack without being dropped.",
        "Product Quality",
    ),
    (
        "The phone is too expensive compared with similar models.",
        "Pricing and Offers",
    ),
    (
        "The camera takes excellent pictures and I am very happy with the purchase.",
        "Positive Feedback",
    ),
]


def evaluate_reviews(
    classifier: ZeroShotTextClassifier,
) -> tuple[int, int, float]:
    """Classify the illustrative reviews and print evaluation details.

    Args:
        classifier: Initialized zero-shot text classifier.

    Returns:
        A tuple containing correct predictions, total reviews, and accuracy.
    """
    correct = 0
    total = len(EVALUATION_DATA)

    for review, expected_category in EVALUATION_DATA:
        try:
            result: dict[str, Any] = classifier.classify(
                review,
                CANDIDATE_LABELS,
                multi_label=False,
            )
        except (InferenceError, TypeError, ValueError) as exc:
            print(
                f"Evaluation stopped: unable to classify review: {exc}",
                file=sys.stderr,
            )
            return correct, total, correct / total if total else 0.0

        predicted_category = result["labels"][0]
        top_score = result["scores"][0]
        matched = predicted_category == expected_category

        if matched:
            correct += 1

        print(f"Review: {review}")
        print(f"Expected: {expected_category}")
        print(f"Predicted: {predicted_category}")
        print(f"Top score: {top_score:.6f}")
        print(f"Match: {'YES' if matched else 'NO'}")
        print()

    accuracy = correct / total if total else 0.0
    print(f"Total correct: {correct}/{total}")
    print(f"Accuracy: {accuracy:.2%}")

    return correct, total, accuracy


def main() -> None:
    """Run the illustrative six-review classifier evaluation."""
    try:
        classifier = ZeroShotTextClassifier()
    except ModelLoadError as exc:
        print(f"Evaluation stopped: unable to load the model: {exc}", file=sys.stderr)
        return

    evaluate_reviews(classifier)


if __name__ == "__main__":
    main()
