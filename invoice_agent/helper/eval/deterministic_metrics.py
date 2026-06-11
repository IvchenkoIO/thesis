from __future__ import annotations

from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any

from .preprocessing import CanonicalDocument, PreprocessingConfig, canonical_line_item_signature


@dataclass(slots=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p = self.precision
        r = self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass(slots=True)
class Coverage:
    present: int = 0
    expected: int = 0

    @property
    def rate(self) -> float:
        return self.present / self.expected if self.expected else 0.0

    def add(self, other: "Coverage") -> None:
        self.present += other.present
        self.expected += other.expected

    def to_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "expected": self.expected,
            "rate": round(self.rate, 4),
        }


@dataclass(slots=True)
class FieldOutcome:
    field_name: str
    status: str
    pred_value: str
    gt_value: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class HeaderEvaluation:
    counts: Counts
    coverage: Coverage
    outcomes: dict[str, FieldOutcome]
    fully_correct: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": self.counts.to_dict(),
            "coverage": self.coverage.to_dict(),
            "outcomes": {name: outcome.to_dict() for name, outcome in self.outcomes.items()},
            "fully_correct": self.fully_correct,
        }


@dataclass(slots=True)
class LineItemEvaluation:
    counts: Counts
    matched_pairs: list[tuple[int, int]]
    exact_row_matches: int
    pred_row_count: int
    gt_row_count: int
    fully_correct: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": self.counts.to_dict(),
            "matched_pairs": [list(pair) for pair in self.matched_pairs],
            "exact_row_matches": self.exact_row_matches,
            "pred_row_count": self.pred_row_count,
            "gt_row_count": self.gt_row_count,
            "fully_correct": self.fully_correct,
        }


@dataclass(slots=True)
class DocumentEvaluation:
    doc_id: str
    all_header: HeaderEvaluation
    common_header: HeaderEvaluation | None
    line_items: LineItemEvaluation | None
    fully_correct_document: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "all_header": self.all_header.to_dict(),
            "common_header": None if self.common_header is None else self.common_header.to_dict(),
            "line_items": None if self.line_items is None else self.line_items.to_dict(),
            "fully_correct_document": self.fully_correct_document,
        }


@dataclass(slots=True)
class FieldAccuracy:
    correct: int = 0
    total: int = 0

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "correct": self.correct,
            "total": self.total,
            "accuracy": round(self.accuracy, 4),
        }


@dataclass(slots=True)
class CorpusEvaluation:
    document_count: int
    all_header_counts: Counts
    all_header_coverage: Coverage
    common_header_counts: Counts | None
    common_header_coverage: Coverage | None
    line_item_counts: Counts | None
    fully_correct_header_rate: float
    fully_correct_document_rate: float
    common_field_accuracy: dict[str, FieldAccuracy] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_count": self.document_count,
            "all_header": self.all_header_counts.to_dict(),
            "all_header_coverage": self.all_header_coverage.to_dict(),
            "common_header": None if self.common_header_counts is None else self.common_header_counts.to_dict(),
            "common_header_coverage": None if self.common_header_coverage is None else self.common_header_coverage.to_dict(),
            "line_items": None if self.line_item_counts is None else self.line_item_counts.to_dict(),
            "fully_correct_header_rate": round(self.fully_correct_header_rate, 4),
            "fully_correct_document_rate": round(self.fully_correct_document_rate, 4),
            "common_field_accuracy": {
                field_name: stats.to_dict() for field_name, stats in sorted(self.common_field_accuracy.items())
            },
        }


def values_match(
    field_name: str,
    pred_value: str,
    gt_value: str,
    *,
    config: PreprocessingConfig,
) -> bool:
    if pred_value == gt_value:
        return True
    if field_name in config.fuzzy_text_fields:
        return SequenceMatcher(None, pred_value, gt_value).ratio() >= config.fuzzy_threshold
    return False


def evaluate_field_coverage(
    pred_fields: dict[str, str],
    gt_fields: dict[str, str],
    *,
    field_subset: set[str] | None = None,
) -> Coverage:
    relevant_gt = {
        field_name
        for field_name, gt_value in gt_fields.items()
        if gt_value and (field_subset is None or field_name in field_subset)
    }
    present = sum(1 for field_name in relevant_gt if pred_fields.get(field_name))
    return Coverage(present=present, expected=len(relevant_gt))


def evaluate_header_fields(
    pred_fields: dict[str, str],
    gt_fields: dict[str, str],
    *,
    config: PreprocessingConfig,
    field_subset: set[str] | None = None,
) -> HeaderEvaluation:
    if field_subset is None:
        relevant_fields = set(pred_fields.keys()) | set(gt_fields.keys())
    else:
        relevant_fields = set(field_subset)

    outcomes: dict[str, FieldOutcome] = {}
    counts = Counts()

    for field_name in sorted(relevant_fields):
        pred_value = pred_fields.get(field_name, "")
        gt_value = gt_fields.get(field_name, "")

        if not pred_value and not gt_value:
            continue

        if pred_value and gt_value and values_match(field_name, pred_value, gt_value, config=config):
            counts.tp += 1
            outcomes[field_name] = FieldOutcome(field_name, "tp", pred_value, gt_value)
        elif gt_value and not pred_value:
            counts.fn += 1
            outcomes[field_name] = FieldOutcome(field_name, "fn_missing", pred_value, gt_value)
        elif pred_value and not gt_value:
            counts.fp += 1
            outcomes[field_name] = FieldOutcome(field_name, "fp_extra", pred_value, gt_value)
        else:
            counts.fp += 1
            counts.fn += 1
            outcomes[field_name] = FieldOutcome(field_name, "mismatch", pred_value, gt_value)

    fully_correct = counts.fp == 0 and counts.fn == 0
    coverage = evaluate_field_coverage(pred_fields, gt_fields, field_subset=field_subset)
    return HeaderEvaluation(counts=counts, coverage=coverage, outcomes=outcomes, fully_correct=fully_correct)


def _line_item_pair_set(item: dict[str, str]) -> set[tuple[str, str]]:
    return {(str(k), str(v)) for k, v in item.items() if v}


def _line_item_similarity(pred_item: dict[str, str], gt_item: dict[str, str]) -> float:
    pred_pairs = _line_item_pair_set(pred_item)
    gt_pairs = _line_item_pair_set(gt_item)
    if not pred_pairs or not gt_pairs:
        return 0.0
    overlap = len(pred_pairs & gt_pairs)
    return (2 * overlap) / (len(pred_pairs) + len(gt_pairs))


def _greedy_match_line_items(
    pred_items: list[dict[str, str]],
    gt_items: list[dict[str, str]],
) -> list[tuple[int, int]]:
    unmatched_pred = set(range(len(pred_items)))
    unmatched_gt = set(range(len(gt_items)))
    matches: list[tuple[int, int]] = []

    while unmatched_pred and unmatched_gt:
        best_pair: tuple[int, int] | None = None
        best_score = 0.0
        for pred_idx in unmatched_pred:
            for gt_idx in unmatched_gt:
                score = _line_item_similarity(pred_items[pred_idx], gt_items[gt_idx])
                if score > best_score:
                    best_score = score
                    best_pair = (pred_idx, gt_idx)
        if best_pair is None or best_score <= 0.0:
            break
        matches.append(best_pair)
        unmatched_pred.remove(best_pair[0])
        unmatched_gt.remove(best_pair[1])

    return matches


def evaluate_line_items(
    pred_items: list[dict[str, str]],
    gt_items: list[dict[str, str]],
    *,
    config: PreprocessingConfig,
) -> LineItemEvaluation:
    counts = Counts()
    matches = _greedy_match_line_items(pred_items, gt_items)
    matched_pred = {pred_idx for pred_idx, _ in matches}
    matched_gt = {gt_idx for _, gt_idx in matches}

    exact_row_matches = 0
    for pred_idx, gt_idx in matches:
        pred_item = pred_items[pred_idx]
        gt_item = gt_items[gt_idx]
        header_eval = evaluate_header_fields(pred_item, gt_item, config=config)
        counts.add(header_eval.counts)
        if canonical_line_item_signature(pred_item) == canonical_line_item_signature(gt_item):
            exact_row_matches += 1

    for pred_idx, pred_item in enumerate(pred_items):
        if pred_idx in matched_pred:
            continue
        counts.fp += len(_line_item_pair_set(pred_item))

    for gt_idx, gt_item in enumerate(gt_items):
        if gt_idx in matched_gt:
            continue
        counts.fn += len(_line_item_pair_set(gt_item))

    fully_correct = (
        counts.fp == 0
        and counts.fn == 0
        and len(pred_items) == len(gt_items)
        and exact_row_matches == len(gt_items)
    )
    return LineItemEvaluation(
        counts=counts,
        matched_pairs=matches,
        exact_row_matches=exact_row_matches,
        pred_row_count=len(pred_items),
        gt_row_count=len(gt_items),
        fully_correct=fully_correct,
    )


def evaluate_document(
    *,
    doc_id: str,
    prediction: CanonicalDocument,
    ground_truth: CanonicalDocument,
    config: PreprocessingConfig | None = None,
    common_header_fields: set[str] | None = None,
    include_line_items: bool = True,
) -> DocumentEvaluation:
    config = config or PreprocessingConfig()

    all_header = evaluate_header_fields(
        prediction.fields,
        ground_truth.fields,
        config=config,
        field_subset=None,
    )

    common_header = None
    if common_header_fields is not None:
        common_header = evaluate_header_fields(
            prediction.fields,
            ground_truth.fields,
            config=config,
            field_subset=set(common_header_fields),
        )

    line_items = None
    if include_line_items:
        line_items = evaluate_line_items(
            prediction.line_items,
            ground_truth.line_items,
            config=config,
        )

    fully_correct_document = all_header.fully_correct and (line_items.fully_correct if line_items is not None else True)
    return DocumentEvaluation(
        doc_id=doc_id,
        all_header=all_header,
        common_header=common_header,
        line_items=line_items,
        fully_correct_document=fully_correct_document,
    )


def aggregate_documents(
    documents: list[DocumentEvaluation],
    *,
    common_header_fields: set[str] | None = None,
) -> CorpusEvaluation:
    all_header_counts = Counts()
    all_header_coverage = Coverage()
    common_header_counts = Counts() if common_header_fields is not None else None
    common_header_coverage = Coverage() if common_header_fields is not None else None
    line_item_counts = Counts() if any(doc.line_items is not None for doc in documents) else None

    fully_correct_header_count = 0
    fully_correct_document_count = 0
    field_accuracy: dict[str, FieldAccuracy] = {
        field_name: FieldAccuracy() for field_name in sorted(common_header_fields or set())
    }

    for document in documents:
        all_header_counts.add(document.all_header.counts)
        all_header_coverage.add(document.all_header.coverage)
        if document.all_header.fully_correct:
            fully_correct_header_count += 1
        if document.fully_correct_document:
            fully_correct_document_count += 1

        if common_header_counts is not None and document.common_header is not None and common_header_coverage is not None:
            common_header_counts.add(document.common_header.counts)
            common_header_coverage.add(document.common_header.coverage)
            for field_name in common_header_fields or set():
                outcome = document.common_header.outcomes.get(field_name)
                if outcome is None or not outcome.gt_value:
                    continue
                stats = field_accuracy[field_name]
                stats.total += 1
                if outcome.status == "tp":
                    stats.correct += 1

        if line_item_counts is not None and document.line_items is not None:
            line_item_counts.add(document.line_items.counts)

    doc_count = len(documents)
    return CorpusEvaluation(
        document_count=doc_count,
        all_header_counts=all_header_counts,
        all_header_coverage=all_header_coverage,
        common_header_counts=common_header_counts,
        common_header_coverage=common_header_coverage,
        line_item_counts=line_item_counts,
        fully_correct_header_rate=(fully_correct_header_count / doc_count if doc_count else 0.0),
        fully_correct_document_rate=(fully_correct_document_count / doc_count if doc_count else 0.0),
        common_field_accuracy=field_accuracy,
    )
