# BART-MNLI Text Classification

## Project Overview

This project implements zero-shot customer review classification using Hugging Face Transformers and the `facebook/bart-large-mnli` model.

Users can provide their own candidate labels without task-specific model training. The same review can therefore be classified across categories such as product quality, delivery issues, customer service, or sentiment.

## Features

- Loads `facebook/bart-large-mnli` through a Hugging Face zero-shot classification pipeline.
- Uses CPU inference explicitly.
- Preprocesses review text and normalizes unnecessary whitespace.
- Validates text input and candidate labels.
- Rejects duplicate candidate labels after surrounding whitespace is trimmed.
- Supports both single-label and multi-label classification.
- Returns pipeline-ranked labels and their model scores.
- Provides clear custom exceptions for model-loading and inference failures.

## Portfolio Highlights

- Python 3.10 implementation with type hints and reusable classes.
- Hugging Face Transformers and `facebook/bart-large-mnli` zero-shot inference.
- CPU-based model execution and candidate-label validation.
- Defensive input, pipeline-output, and exception handling.
- pytest coverage with mocked pipeline responses.
- Command-line interface with interactive and argument-based input.

## Project Structure

```text
bart-mnli-text-classification/
├── .gitignore
├── .vscode/
│   └── settings.json
├── text_classifier/
│   ├── __init__.py
│   ├── classifier.py
│   └── text_utils.py
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py
│   ├── test_main.py
│   └── test_text_utils.py
├── examples/
│   ├── evaluate_classifier.py
│   ├── evaluate_sentiment.py
│   └── evaluate_sentiment_hypotheses.py
├── main.py
├── requirements.txt
└── README.md
```

The `main.py` CLI accepts review text and custom candidate labels as command-line arguments. If either value is omitted, it prompts for the missing input interactively and accepts comma-separated labels. The optional `--multi-label` mode enables independent label scoring, and the CLI prints the original review with ranked labels and their scores.

## Installation

Python 3.10 or newer is recommended.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the CPU-only PyTorch build first:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
```

Then install the remaining pinned requirements. This preserves the already-installed CPU-only PyTorch build:

```bash
python -m pip install -r requirements.txt
```

## Quick Start

Run the CLI with custom candidate labels:

```bash
python main.py --text "The phone battery drains quickly after a full charge." --labels "Battery and Performance,Delivery Issues,Customer Service"
```

Run the test suite:

```bash
python -m pytest -v
```

## Model Requirements

The `facebook/bart-large-mnli` model weights are downloaded from Hugging Face on first real inference if they are not already cached. Unit tests use mocked pipeline responses, so they do not load or download the real model.

## Usage

```python
from text_classifier.classifier import ZeroShotTextClassifier

classifier = ZeroShotTextClassifier()

review = "The phone battery drains very quickly, even after a full charge."
candidate_labels = [
    "Battery and Performance",
    "Delivery Issues",
    "Customer Service",
]

result = classifier.classify(
    review,
    candidate_labels,
    multi_label=False,
)

print(result["sequence"])
print(result["labels"])
print(result["scores"])
```

The returned dictionary contains these explicitly named keys:

- `"sequence"`: the preprocessed input text.
- `"labels"`: candidate labels ranked in descending pipeline score order.
- `"scores"`: model scores corresponding to each ranked label.

Set `multi_label=True` when candidate labels may apply independently rather than as mutually exclusive categories.

## Architecture / Workflow

```text
Input text -> whitespace preprocessing -> BART-MNLI zero-shot pipeline -> candidate-label scores -> ranked output
```

The classifier validates the text and candidate labels, sends the preprocessed review to the Hugging Face pipeline with `multi_label` set explicitly, and returns the pipeline-ranked labels and scores.

The `main.py` CLI accepts review text and custom candidate labels interactively or as arguments.

## CLI Output

A command produces formatted ranked output. The following scores are illustrative, not benchmark results:

```text
Original review:
The phone battery drains very quickly after a full charge.

Predicted labels:
- Battery and Performance: 0.8832
- Delivery Issues: 0.0819
- Customer Service: 0.0349
```

## Evaluation

The project includes small, illustrative evaluation scripts. Each experiment uses the same six manually written reviews but changes the candidate-label wording:

- Topic classification with `examples/evaluate_classifier.py`: 5/6 correct, 83.33% accuracy.
- Short sentiment labels with `examples/evaluate_sentiment.py`: 4/6 correct, 66.67% accuracy.
- Descriptive sentiment hypotheses with `examples/evaluate_sentiment_hypotheses.py`: 6/6 correct, 100% accuracy.

These values demonstrate how candidate-label design can affect zero-shot predictions on the included examples only. They do not establish production accuracy or a statistically reliable benchmark.

## Limitations

- Pipeline scores are relative to the supplied candidate labels and are not calibrated probabilities.
- Candidate-label wording and description quality can significantly affect predictions.
- The evaluations contain only six manually written examples per experiment and are not reliable production benchmarks.
- CPU inference can be slower than GPU inference.
- The model requires external weights; model-loading or inference may fail without network access or sufficient cached/downloaded model files.

## Future Improvements

- Add a larger and more diverse evaluation dataset.
- Implement a command-line interface in `main.py`.
- Add performance benchmarking and runtime comparison.
- Add more robust evaluation metrics, such as precision, recall, confusion matrices, and macro or weighted averages.
- Enhance the command-line interface with additional configuration options and more flexible input/output handling.
