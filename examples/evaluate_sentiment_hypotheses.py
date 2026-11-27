"""Controlled experiment using descriptive sentiment hypotheses with BART-MNLI."""

import math
import sys
from numbers import Real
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
            result: Any = classifier.classify(
                review,
                CANDIDATE_LABELS,
                multi_label=False,
            )

            if not isinstance(result, dict):
                raise ValueError("Classifier result must be a dictionary")

            missing_keys = [
                key for key in ("sequence", "labels", "scores")
                if key not in result
            ]
            if missing_keys:
                raise ValueError(
                    "Classifier result is missing required key(s): "
                    + ", ".join(missing_keys)
                )

            if not isinstance(result["sequence"], str):
                raise ValueError("Classifier result sequence must be a string")

            labels = result["labels"]
            scores = result["scores"]

            if not isinstance(labels, list) or not isinstance(scores, list):
                raise ValueError("Classifier result labels and scores must be lists")
            if not labels or not scores:
                raise ValueError("Classifier result lists must not be empty")
            if len(labels) != len(scores):
                raise ValueError(
                    "Classifier result labels and scores must have equal lengths"
                )

            predicted_descriptive_label = labels[0]
            if predicted_descriptive_label not in LABEL_TO_SENTIMENT:
                raise ValueError(
                    "Unexpected predicted label: "
                    f"{predicted_descriptive_label!r}"
                )

            predicted_sentiment = LABEL_TO_SENTIMENT[predicted_descriptive_label]

            top_score = scores[0]
            if isinstance(top_score, bool) or not isinstance(top_score, Real):
                raise ValueError("Classifier result top score must be numeric")
            try:
                top_score = float(top_score)
            except (OverflowError, TypeError) as exc:
                raise ValueError("Classifier result top score must be finite") from exc
            if not math.isfinite(top_score):
                raise ValueError("Classifier result top score must be finite")
        except (InferenceError, TypeError, ValueError) as exc:
            print(
                f"Evaluation stopped: unable to classify review: {exc}",
                file=sys.stderr,
            )
            return correct, total, correct / total if total else 0.0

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
