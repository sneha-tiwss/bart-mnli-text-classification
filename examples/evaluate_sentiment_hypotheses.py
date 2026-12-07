"""Controlled experiment using descriptive sentiment hypotheses with BART-MNLI."""

import sys
from typing import Any

from text_classifier.classifier import (
    InferenceError,
    ModelLoadError,
    ZeroShotTextClassifier,
)


CANDIDATE_LABELS = [
    "The customer is satisfied with the product or service.",
    "The customer is dissatisfied with the product or service.",
    "The customer is describing facts without expressing satisfaction or dissatisfaction.",
]

LABEL_TO_SENTIMENT = {
    CANDIDATE_LABELS[0]: "Positive",
    CANDIDATE_LABELS[1]: "Negative",
    CANDIDATE_LABELS[2]: "Neutral",
}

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


def evaluate_sentiment_hypotheses(
    classifier: ZeroShotTextClassifier,
) -> tuple[int, int, float]:
    """Evaluate reviews using descriptive sentiment hypotheses.

    Args:
        classifier: Initialized zero-shot text classifier.

    Returns:
        A tuple containing correct predictions, total reviews, and accuracy.
    """
    # These descriptive hypotheses are compared with short sentiment labels
    # to illustrate how candidate-label wording can affect zero-shot classification.
    print("Illustrative six-example experiment; not a production benchmark.")

    correct = 0
    total = len(EVALUATION_DATA)

    for review, expected_sentiment in EVALUATION_DATA:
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

        # classify() guarantees that the returned labels are exactly the
        # candidate labels, so the top label is always a key of this mapping.
        predicted_sentiment = LABEL_TO_SENTIMENT[result["labels"][0]]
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
    """Run the controlled descriptive-label sentiment experiment."""
    try:
        classifier = ZeroShotTextClassifier()
    except ModelLoadError as exc:
        print(f"Evaluation stopped: unable to load the model: {exc}", file=sys.stderr)
        return

    evaluate_sentiment_hypotheses(classifier)


if __name__ == "__main__":
    main()
