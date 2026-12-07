"""Hugging Face model loading for zero-shot text classification."""

import math
from numbers import Real
from typing import Any

from transformers import pipeline

from text_classifier.text_utils import preprocess_text

DEFAULT_MODEL_NAME = "facebook/bart-large-mnli"
# Hugging Face Hub commit of the default model used to produce the README results.
DEFAULT_MODEL_REVISION = "d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"


class ModelLoadError(RuntimeError):
    """Raised when the zero-shot classification pipeline cannot be loaded."""


class InferenceError(RuntimeError):
    """Raised when the zero-shot classification pipeline cannot perform inference."""


class ZeroShotTextClassifier:
    """Load and retain a Hugging Face zero-shot classification pipeline."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        revision: str | None = None,
    ) -> None:
        """Initialize the classifier and load its pipeline on CPU.

        Args:
            model_name: Hugging Face model name or local model identifier.
            revision: Model revision (branch, tag, or full commit hash). When
                omitted, the default model is pinned to ``DEFAULT_MODEL_REVISION``;
                other models use the Hugging Face Hub's default branch.

        Raises:
            ModelLoadError: If the zero-shot classification pipeline cannot be loaded.
        """
        if revision is None and model_name == DEFAULT_MODEL_NAME:
            revision = DEFAULT_MODEL_REVISION

        self.model_name = model_name
        self.revision = revision

        try:
            self.pipeline: Any = pipeline(
                "zero-shot-classification",
                model=model_name,
                revision=revision,
                device=-1,
            )
        except Exception as exc:
            message = f"Failed to load zero-shot classification model '{model_name}'"
            if revision is not None:
                message += f" at revision '{revision}'"
            raise ModelLoadError(message) from exc

    def classify(
        self,
        text: str,
        candidate_labels: list[str],
        multi_label: bool = False,
    ) -> dict[str, Any]:
        """Classify preprocessed text against a validated set of candidate labels.

        Candidate labels are trimmed of leading and trailing whitespace before
        inference, and the trimmed labels are the ones returned. Each label's
        capitalization is preserved. Labels are duplicates if they are equal
        after trimming and ignoring case (for example, ``"Quality"`` and
        ``" quality "``).

        Args:
            text: Customer review or other text to classify.
            candidate_labels: Labels against which to classify the text.
            multi_label: Whether labels may receive independent scores.

        Returns:
            A dictionary containing ``sequence``, ``labels``, and ``scores``.
            ``labels`` contains every trimmed candidate label exactly once,
            ranked by score.

        Raises:
            TypeError: If text or candidate-label types are invalid, or
                ``multi_label`` is not a boolean.
            ValueError: If text is empty, labels are insufficient or empty after
                trimming, or duplicate labels are present after trimming
                whitespace and ignoring case.
            InferenceError: If the pipeline raises an exception during inference
                or returns malformed output, including labels that differ from
                the requested candidate labels. The original exception is
                preserved as the exception cause when applicable.
        """
        validated_text = preprocess_text(text)

        if not isinstance(candidate_labels, list):
            raise TypeError("candidate_labels must be a list")
        if len(candidate_labels) < 2:
            raise ValueError("candidate_labels must contain at least two labels")
        if not isinstance(multi_label, bool):
            raise TypeError("multi_label must be a boolean")

        normalized_labels: list[str] = []
        seen_labels: set[str] = set()

        for label in candidate_labels:
            if not isinstance(label, str):
                raise TypeError("every candidate label must be a string")

            trimmed_label = label.strip()
            if not trimmed_label:
                raise ValueError("candidate labels must not be empty or whitespace-only")

            duplicate_key = trimmed_label.casefold()
            if duplicate_key in seen_labels:
                raise ValueError("candidate_labels must not contain duplicates")

            seen_labels.add(duplicate_key)
            normalized_labels.append(trimmed_label)

        try:
            result = self.pipeline(
                validated_text,
                candidate_labels=normalized_labels,
                multi_label=multi_label,
            )
        except Exception as exc:
            raise InferenceError(
                f"Failed to classify text with model '{self.model_name}'"
            ) from exc

        try:
            if not isinstance(result, dict):
                raise ValueError("pipeline result must be a dictionary")

            missing_keys = [
                key for key in ("sequence", "labels", "scores")
                if key not in result
            ]
            if missing_keys:
                raise ValueError(
                    "pipeline result is missing required key(s): "
                    + ", ".join(missing_keys)
                )

            sequence = result["sequence"]
            labels = result["labels"]
            scores = result["scores"]

            if not isinstance(sequence, str):
                raise ValueError("pipeline result sequence must be a string")

            if not isinstance(labels, list):
                raise ValueError("pipeline result labels must be a list")
            if not labels:
                raise ValueError("pipeline result labels must not be empty")
            if any(not isinstance(label, str) or not label.strip() for label in labels):
                raise ValueError(
                    "pipeline result labels must contain only non-empty strings"
                )

            if not isinstance(scores, list):
                raise ValueError("pipeline result scores must be a list")
            if not scores:
                raise ValueError("pipeline result scores must not be empty")

            for score in scores:
                if isinstance(score, bool) or not isinstance(score, Real):
                    raise ValueError(
                        "pipeline result scores must contain only finite numeric values"
                    )
                try:
                    numeric_score = float(score)
                except (OverflowError, TypeError) as exc:
                    raise ValueError(
                        "pipeline result scores must contain only finite numeric values"
                    ) from exc
                if not math.isfinite(numeric_score):
                    raise ValueError(
                        "pipeline result scores must contain only finite numeric values"
                    )

            if len(labels) != len(scores):
                raise ValueError(
                    "pipeline result labels and scores must have equal lengths"
                )

            if sorted(labels) != sorted(normalized_labels):
                raise ValueError(
                    "pipeline result labels must match the requested candidate labels"
                )

        except ValueError as exc:
            raise InferenceError(
                f"Failed to classify text with model '{self.model_name}': "
                f"malformed pipeline output ({exc})"
            ) from exc

        return {
            "sequence": sequence,
            "labels": list(labels),
            "scores": list(scores),
        }
