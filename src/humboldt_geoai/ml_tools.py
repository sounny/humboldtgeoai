"""Supervised learning tools: assessment, regression, forests, validation.

Implements the workflows taught in *Geospatial Supervised Learning using
R* (Maxwell, Farhadpour, and Solouki, https://www.wvview.org/gslr/
index.html): accuracy assessment (Chapter 8), linear regression
(Chapter 9), random forest with permutation importance (Chapter 10),
cross-validation model workflows (Chapters 13-14), and spatial
resampling (Chapter 15). Inputs are CSV text tables and outputs are
markdown tables, matching the other Humboldt tools. Models are compact
pure-Python implementations so the tools run anywhere Humboldt runs.
"""

from __future__ import annotations

import csv
import io
import math
import random
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from humboldt_geoai.validation import format_invalid_notes

_PIVOT_TOLERANCE = 1e-12
_MAX_SPLIT_THRESHOLDS = 24
_RF_TREES_FOR_CV = 25

# A decision tree node is either ("leaf", label) or
# ("node", feature_index, threshold, left_node, right_node).
TreeNode = Tuple


def _read_records(text: str) -> List[List[str]]:
    reader = csv.reader(io.StringIO(text or ""))
    return [
        [cell.strip() for cell in record]
        for record in reader
        if any(cell.strip() for cell in record)
    ]


def _parse_supervised(
    text: str, target: str
) -> Tuple[List[str], List[List[float]], List[str], List[Tuple[str, str]]]:
    """Parse a CSV table into feature names, feature rows, and labels.

    The target column is named by ``target`` or defaults to the last
    column. Feature columns must be numeric; rows that fail to parse are
    collected as invalid entries.
    """
    records = _read_records(text)
    invalid: List[Tuple[str, str]] = []
    if len(records) < 2:
        return [], [], [], invalid
    header = [name.lower() for name in records[0]]
    target_index = header.index(target.lower()) if target else len(header) - 1
    if target and target.lower() not in header:
        invalid.append((target, "Target column not found"))
        return [], [], [], invalid
    feature_names = [
        name for position, name in enumerate(records[0]) if position != target_index
    ]
    features: List[List[float]] = []
    labels: List[str] = []
    for record in records[1:]:
        if len(record) != len(header):
            invalid.append((", ".join(record), "Wrong number of fields"))
            continue
        row: List[float] = []
        problem = ""
        for position, cell in enumerate(record):
            if position == target_index:
                continue
            try:
                row.append(float(cell))
            except ValueError:
                problem = f"Non-numeric feature value '{cell}'"
                break
        if problem:
            invalid.append((", ".join(record), problem))
            continue
        features.append(row)
        labels.append(record[target_index])
    return feature_names, features, labels, invalid


def assess_classification(data: str) -> str:
    """Assess a classification with a confusion matrix and metrics.

    Input format: CSV text with one row per sample holding a reference
    label and a predicted label, either as a header row followed by two
    columns or as bare ``reference,predicted`` lines. Following the
    remote-sensing convention used in Chapter 8 of *Geospatial
    Supervised Learning using R*, matrix rows are predictions and
    columns are reference labels. Reports overall accuracy, Cohen's
    kappa, balanced accuracy, macro F1, and per-class producer's
    accuracy (recall), user's accuracy (precision), and F1 score.
    """
    pairs, invalid = _parse_label_pairs(data)
    if not pairs:
        return "No valid label pairs provided." + format_invalid_notes(invalid)
    classes = sorted({label for pair in pairs for label in pair})
    counts = {pred: Counter() for pred in classes}
    for reference, predicted in pairs:
        counts[predicted][reference] += 1
    lines = ["Confusion matrix (rows = predicted, columns = reference):", ""]
    lines.append("| Predicted | " + " | ".join(classes) + " |")
    lines.append("| --- |" + " --- |" * len(classes))
    for predicted in classes:
        cells = " | ".join(str(counts[predicted][ref]) for ref in classes)
        lines.append(f"| {predicted} | {cells} |")
    lines.extend(_assessment_summary(classes, counts, len(pairs)))
    return "\n".join(lines) + format_invalid_notes(invalid)


def _assessment_summary(
    classes: List[str], counts: Dict[str, Counter], total: int
) -> List[str]:
    correct = sum(counts[label][label] for label in classes)
    overall = correct / total
    row_totals = {pred: sum(counts[pred].values()) for pred in classes}
    col_totals = {
        ref: sum(counts[pred][ref] for pred in classes) for ref in classes
    }
    expected = sum(row_totals[c] * col_totals[c] for c in classes) / (total * total)
    if expected == 1:
        kappa = 1.0 if overall == 1 else 0.0
    else:
        kappa = (overall - expected) / (1 - expected)
    per_class = _per_class_metrics(classes, counts, row_totals, col_totals)
    balanced = sum(entry[0] for entry in per_class.values()) / len(classes)
    macro_f1 = sum(entry[2] for entry in per_class.values()) / len(classes)
    lines = ["", "| Metric | Value |", "| --- | --- |"]
    lines.append(f"| Overall accuracy | {overall:.4f} |")
    lines.append(f"| Kappa | {kappa:.4f} |")
    lines.append(f"| Balanced accuracy | {balanced:.4f} |")
    lines.append(f"| Macro F1 | {macro_f1:.4f} |")
    lines.append("")
    lines.append("| Class | Producer's (recall) | User's (precision) | F1 |")
    lines.append("| --- | --- | --- | --- |")
    for label in classes:
        producer, user, f1 = per_class[label]
        lines.append(f"| {label} | {producer:.4f} | {user:.4f} | {f1:.4f} |")
    return lines


def _parse_label_pairs(
    data: str,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    records = _read_records(data)
    pairs: List[Tuple[str, str]] = []
    invalid: List[Tuple[str, str]] = []
    if not records:
        return pairs, invalid
    first = records[0]
    start = 0
    if len(first) >= 2 and not _looks_like_label_pair(first):
        start = 1
    for record in records[start:]:
        if len(record) < 2:
            invalid.append((", ".join(record), "Expected reference,predicted"))
            continue
        pairs.append((record[0], record[1]))
    return pairs, invalid


def _looks_like_label_pair(record: List[str]) -> bool:
    header_words = {"reference", "ref", "truth", "predicted", "pred", "estimate"}
    return not any(cell.lower() in header_words for cell in record[:2])


def _per_class_metrics(
    classes: List[str],
    counts: Dict[str, Counter],
    row_totals: Dict[str, int],
    col_totals: Dict[str, int],
) -> Dict[str, Tuple[float, float, float]]:
    metrics: Dict[str, Tuple[float, float, float]] = {}
    for label in classes:
        diagonal = counts[label][label]
        producer = diagonal / col_totals[label] if col_totals[label] else 0.0
        user = diagonal / row_totals[label] if row_totals[label] else 0.0
        if producer + user == 0:
            f1 = 0.0
        else:
            f1 = 2 * producer * user / (producer + user)
        metrics[label] = (producer, user, f1)
    return metrics


def fit_linear_regression(data: str, target: str = "") -> str:
    """Fit an ordinary least squares linear regression to a CSV table.

    Input format: CSV text with a header row; the target column is named
    by ``target`` or defaults to the last column, and every other column
    is a numeric predictor. Follows Chapter 9 of *Geospatial Supervised
    Learning using R*: reports the fitted coefficients plus the Chapter
    8 regression metrics (R-squared, adjusted R-squared, RMSE, and MAE).
    """
    names, features, labels, invalid = _parse_supervised(data, target)
    response: List[float] = []
    usable: List[List[float]] = []
    for row, label in zip(features, labels):
        try:
            response.append(float(label))
        except ValueError:
            invalid.append((label, "Non-numeric response value"))
            continue
        usable.append(row)
    if len(usable) < 2 or not names:
        return "Not enough numeric data to fit a regression." + format_invalid_notes(
            invalid
        )
    coefficients = _solve_least_squares(usable, response)
    if coefficients is None:
        return (
            "The predictor matrix is singular; the regression cannot be fit."
            + format_invalid_notes(invalid)
        )
    fitted = [
        coefficients[0] + sum(coef * value for coef, value in zip(coefficients[1:], row))
        for row in usable
    ]
    residuals = [actual - estimate for actual, estimate in zip(response, fitted)]
    count = len(response)
    mean_response = sum(response) / count
    ss_res = sum(value * value for value in residuals)
    ss_tot = sum((value - mean_response) ** 2 for value in response)
    r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
    predictors = len(names)
    dof = count - predictors - 1
    if dof > 0:
        adjusted = 1 - (1 - r_squared) * (count - 1) / dof
    else:
        adjusted = r_squared
    rmse = math.sqrt(ss_res / count)
    mae = sum(abs(value) for value in residuals) / count
    lines = ["| Term | Coefficient |", "| --- | --- |"]
    lines.append(f"| Intercept | {coefficients[0]:.6f} |")
    for name, coefficient in zip(names, coefficients[1:]):
        lines.append(f"| {name} | {coefficient:.6f} |")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Samples | {count} |")
    lines.append(f"| R-squared | {r_squared:.4f} |")
    lines.append(f"| Adjusted R-squared | {adjusted:.4f} |")
    lines.append(f"| RMSE | {rmse:.4f} |")
    lines.append(f"| MAE | {mae:.4f} |")
    return "\n".join(lines) + format_invalid_notes(invalid)


def _solve_least_squares(
    features: List[List[float]], response: List[float]
) -> Optional[List[float]]:
    width = len(features[0]) + 1
    normal = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for row, value in zip(features, response):
        design = [1.0] + row
        for i in range(width):
            rhs[i] += design[i] * value
            for j in range(width):
                normal[i][j] += design[i] * design[j]
    return _gaussian_solve(normal, rhs)


def _gaussian_solve(
    matrix: List[List[float]], rhs: List[float]
) -> Optional[List[float]]:
    size = len(rhs)
    augmented = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(augmented[r][column]))
        if abs(augmented[pivot][column]) < _PIVOT_TOLERANCE:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column] / pivot_value
            if factor == 0:
                continue
            for k in range(column, size + 1):
                augmented[row][k] -= factor * augmented[column][k]
    return [augmented[i][size] / augmented[i][i] for i in range(size)]


def _gini(labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    return 1.0 - sum((count / total) ** 2 for count in counts.values())


def _majority(labels: Sequence[str]) -> str:
    counts = Counter(labels)
    best = max(sorted(counts), key=lambda label: counts[label])
    return best


def _candidate_thresholds(values: List[float]) -> List[float]:
    thresholds = [(values[i] + values[i + 1]) / 2 for i in range(len(values) - 1)]
    if len(thresholds) > _MAX_SPLIT_THRESHOLDS:
        step = len(thresholds) / _MAX_SPLIT_THRESHOLDS
        thresholds = [
            thresholds[int(position * step)]
            for position in range(_MAX_SPLIT_THRESHOLDS)
        ]
    return thresholds


def _best_split(
    features: List[List[float]],
    labels: List[str],
    indices: List[int],
    candidates: List[int],
) -> Optional[Tuple[float, int, float]]:
    best: Optional[Tuple[float, int, float]] = None
    total = len(indices)
    for feature in candidates:
        values = sorted({features[i][feature] for i in indices})
        if len(values) < 2:
            continue
        for threshold in _candidate_thresholds(values):
            left = [labels[i] for i in indices if features[i][feature] <= threshold]
            right = [labels[i] for i in indices if features[i][feature] > threshold]
            if not left or not right:
                continue
            score = (len(left) * _gini(left) + len(right) * _gini(right)) / total
            if best is None or score < best[0]:
                best = (score, feature, threshold)
    return best


def _build_tree(
    features: List[List[float]],
    labels: List[str],
    indices: List[int],
    depth: int,
    max_depth: int,
    rng: random.Random,
) -> TreeNode:
    node_labels = [labels[i] for i in indices]
    if len(set(node_labels)) == 1 or depth >= max_depth or len(indices) < 2:
        return ("leaf", _majority(node_labels))
    width = len(features[0])
    subset_size = max(1, int(math.sqrt(width)))
    candidates = rng.sample(range(width), min(subset_size, width))
    split = _best_split(features, labels, indices, candidates)
    if split is None:
        return ("leaf", _majority(node_labels))
    _, feature, threshold = split
    left = [i for i in indices if features[i][feature] <= threshold]
    right = [i for i in indices if features[i][feature] > threshold]
    if not left or not right:
        return ("leaf", _majority(node_labels))
    return (
        "node",
        feature,
        threshold,
        _build_tree(features, labels, left, depth + 1, max_depth, rng),
        _build_tree(features, labels, right, depth + 1, max_depth, rng),
    )


def _predict_tree(node: TreeNode, row: List[float]) -> str:
    while node[0] == "node":
        _, feature, threshold, left, right = node
        node = left if row[feature] <= threshold else right
    return str(node[1])


def _train_forest(
    features: List[List[float]],
    labels: List[str],
    n_trees: int,
    max_depth: int,
    seed: int,
) -> List[Tuple[TreeNode, List[int]]]:
    rng = random.Random(seed)
    total = len(labels)
    forest: List[Tuple[TreeNode, List[int]]] = []
    for _ in range(n_trees):
        bootstrap = [rng.randrange(total) for _ in range(total)]
        in_bag = set(bootstrap)
        oob = [i for i in range(total) if i not in in_bag]
        tree = _build_tree(features, labels, bootstrap, 0, max_depth, rng)
        forest.append((tree, oob))
    return forest


def train_random_forest(
    data: str,
    target: str = "",
    n_trees: int = 50,
    max_depth: int = 10,
    seed: int = 42,
) -> str:
    """Train a random forest classifier and rank predictor importance.

    Input format: CSV text with a header row; the target column is named
    by ``target`` or defaults to the last column, and every other column
    is a numeric predictor. Implements Chapter 10 of *Geospatial
    Supervised Learning using R*: a bootstrap-aggregated forest of
    classification trees scored with out-of-bag (OOB) samples, plus
    permutation importance measured as the mean drop in per-tree OOB
    accuracy when a predictor is shuffled.
    """
    names, features, labels, invalid = _parse_supervised(data, target)
    if len(labels) < 2 or not names:
        return "Not enough numeric data to train a forest." + format_invalid_notes(
            invalid
        )
    forest = _train_forest(features, labels, n_trees, max_depth, seed)
    votes: Dict[int, List[str]] = {}
    for tree, oob in forest:
        for index in oob:
            votes.setdefault(index, []).append(_predict_tree(tree, features[index]))
    scored = [(labels[i], _majority(votes[i])) for i in sorted(votes)]
    oob_accuracy = (
        sum(1 for actual, predicted in scored if actual == predicted) / len(scored)
        if scored
        else 0.0
    )
    importance = _permutation_importance(forest, features, labels, seed)
    lines = ["| Item | Value |", "| --- | --- |"]
    lines.append(f"| Trees | {n_trees} |")
    lines.append(f"| Samples | {len(labels)} |")
    lines.append(f"| Predictors | {len(names)} |")
    lines.append(f"| Out-of-bag accuracy | {oob_accuracy:.4f} |")
    lines.append("")
    lines.append("| Predictor | Permutation importance |")
    lines.append("| --- | --- |")
    ranked = sorted(
        zip(names, importance), key=lambda pair: pair[1], reverse=True
    )
    for name, value in ranked:
        lines.append(f"| {name} | {value:.4f} |")
    return "\n".join(lines) + format_invalid_notes(invalid)


def _permutation_importance(
    forest: List[Tuple[TreeNode, List[int]]],
    features: List[List[float]],
    labels: List[str],
    seed: int,
) -> List[float]:
    width = len(features[0])
    drops = [0.0] * width
    used = 0
    for tree_index, (tree, oob) in enumerate(forest):
        if len(oob) < 2:
            continue
        used += 1
        base = _tree_accuracy(tree, features, labels, oob)
        rng = random.Random(seed + tree_index)
        for feature in range(width):
            shuffled = [features[i][:] for i in oob]
            column = [row[feature] for row in shuffled]
            rng.shuffle(column)
            for row, value in zip(shuffled, column):
                row[feature] = value
            correct = sum(
                1
                for row, index in zip(shuffled, oob)
                if _predict_tree(tree, row) == labels[index]
            )
            drops[feature] += base - correct / len(oob)
    if used == 0:
        return drops
    return [value / used for value in drops]


def _tree_accuracy(
    tree: TreeNode,
    features: List[List[float]],
    labels: List[str],
    indices: List[int],
) -> float:
    correct = sum(
        1 for i in indices if _predict_tree(tree, features[i]) == labels[i]
    )
    return correct / len(indices)


def _knn_predict(
    train_features: List[List[float]],
    train_labels: List[str],
    row: List[float],
    k: int,
) -> str:
    distances = []
    for index, train_row in enumerate(train_features):
        distance = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(row, train_row))
        )
        distances.append((distance, index))
    distances.sort()
    neighbors = [train_labels[index] for _, index in distances[:k]]
    return _majority(neighbors)


def _predict_with_method(
    method: str,
    train_features: List[List[float]],
    train_labels: List[str],
    row: List[float],
    seed: int,
) -> str:
    if method == "random_forest":
        forest = _train_forest(
            train_features, train_labels, _RF_TREES_FOR_CV, 10, seed
        )
        votes = [_predict_tree(tree, row) for tree, _ in forest]
        return _majority(votes)
    return _knn_predict(train_features, train_labels, row, 3)


def _evaluate_folds(
    features: List[List[float]],
    labels: List[str],
    fold_of: List[int],
    folds: int,
    method: str,
    seed: int,
) -> str:
    lines = ["| Fold | Analysis | Assessment | Accuracy |", "| --- | --- | --- | --- |"]
    accuracies: List[float] = []
    for fold in range(folds):
        test = [i for i in range(len(labels)) if fold_of[i] == fold]
        train = [i for i in range(len(labels)) if fold_of[i] != fold]
        if not test or not train:
            continue
        train_features = [features[i] for i in train]
        train_labels = [labels[i] for i in train]
        correct = 0
        for i in test:
            predicted = _predict_with_method(
                method, train_features, train_labels, features[i], seed + fold
            )
            if predicted == labels[i]:
                correct += 1
        accuracy = correct / len(test)
        accuracies.append(accuracy)
        lines.append(
            f"| {fold + 1} | {len(train)} | {len(test)} | {accuracy:.4f} |"
        )
    if accuracies:
        mean_accuracy = sum(accuracies) / len(accuracies)
        lines.append(f"| Mean |  |  | {mean_accuracy:.4f} |")
    return "\n".join(lines)


def cross_validate(
    data: str,
    target: str = "",
    method: str = "knn",
    folds: int = 5,
    seed: int = 42,
) -> str:
    """Evaluate a classifier with random k-fold cross-validation.

    Input format: CSV text with a header row; the target column is named
    by ``target`` or defaults to the last column. ``method`` is ``knn``
    (k = 3) or ``random_forest``. Follows the tidymodels workflow of
    Chapters 13-14 of *Geospatial Supervised Learning using R*: samples
    are shuffled with ``seed`` and dealt round-robin into ``folds``
    assessment sets, and per-fold and mean accuracy are reported.
    """
    _, features, labels, invalid = _parse_supervised(data, target)
    if len(labels) < folds or folds < 2:
        return (
            "Cross-validation needs at least as many samples as folds (min 2)."
            + format_invalid_notes(invalid)
        )
    rng = random.Random(seed)
    order = list(range(len(labels)))
    rng.shuffle(order)
    fold_of = [0] * len(labels)
    for position, index in enumerate(order):
        fold_of[index] = position % folds
    table = _evaluate_folds(features, labels, fold_of, folds, method, seed)
    return table + format_invalid_notes(invalid)


_X_NAMES = {"x", "lon", "longitude", "long"}
_Y_NAMES = {"y", "lat", "latitude"}


def spatial_cross_validate(
    data: str,
    target: str = "",
    method: str = "knn",
    folds: int = 5,
    seed: int = 42,
    strategy: str = "block_snake",
    group_column: str = "",
) -> str:
    """Evaluate a classifier with spatial cross-validation.

    Input format: CSV text with a header row; the target column is named
    by ``target`` or defaults to the last column. Implements the spatial
    resampling methods of Chapter 15 of *Geospatial Supervised Learning
    using R*, which guard against the overly optimistic estimates that
    random resampling gives for spatially autocorrelated data:

    - ``block_snake`` / ``block_continuous`` / ``block_random``: samples
      are grouped into a regular grid of blocks over the coordinate
      columns (named x/lon and y/lat), and whole blocks are dealt into
      folds in snake order, in row order, or at random.
    - ``leave_location_out``: every sample sharing the ``group_column``
      value stays in the same fold.

    Coordinate and group columns are used for partitioning only, not as
    predictors. ``method`` is ``knn`` (k = 3) or ``random_forest``.
    """
    parsed = _parse_spatial(data, target, group_column)
    features, labels, coords, groups, invalid = parsed
    if len(labels) < folds or folds < 2:
        return (
            "Spatial cross-validation needs at least as many samples as folds."
            + format_invalid_notes(invalid)
        )
    rng = random.Random(seed)
    if strategy == "leave_location_out":
        if not group_column:
            return "leave_location_out requires a group_column value."
        fold_of = _group_folds(groups, folds, rng)
    else:
        if any(coord is None for coord in coords):
            return (
                "Block strategies need coordinate columns named x/lon and y/lat."
                + format_invalid_notes(invalid)
            )
        fold_of = _block_folds(coords, folds, strategy, rng)
    table = _evaluate_folds(features, labels, fold_of, folds, method, seed)
    return table + format_invalid_notes(invalid)


def _parse_spatial(
    text: str, target: str, group_column: str
) -> Tuple[
    List[List[float]],
    List[str],
    List[Optional[Tuple[float, float]]],
    List[str],
    List[Tuple[str, str]],
]:
    records = _read_records(text)
    invalid: List[Tuple[str, str]] = []
    features: List[List[float]] = []
    labels: List[str] = []
    coords: List[Optional[Tuple[float, float]]] = []
    groups: List[str] = []
    if len(records) < 2:
        return features, labels, coords, groups, invalid
    header = [name.lower() for name in records[0]]
    target_index = header.index(target.lower()) if target else len(header) - 1
    group_index = header.index(group_column.lower()) if group_column else -1
    x_index = next((i for i, name in enumerate(header) if name in _X_NAMES), -1)
    y_index = next((i for i, name in enumerate(header) if name in _Y_NAMES), -1)
    skipped = {target_index, group_index, x_index, y_index}
    for record in records[1:]:
        if len(record) != len(header):
            invalid.append((", ".join(record), "Wrong number of fields"))
            continue
        row: List[float] = []
        problem = ""
        for position, cell in enumerate(record):
            if position in skipped:
                continue
            try:
                row.append(float(cell))
            except ValueError:
                problem = f"Non-numeric feature value '{cell}'"
                break
        if problem:
            invalid.append((", ".join(record), problem))
            continue
        features.append(row)
        labels.append(record[target_index])
        groups.append(record[group_index] if group_index >= 0 else "")
        if x_index >= 0 and y_index >= 0:
            try:
                coords.append((float(record[x_index]), float(record[y_index])))
            except ValueError:
                coords.append(None)
        else:
            coords.append(None)
    return features, labels, coords, groups, invalid


def _group_folds(groups: List[str], folds: int, rng: random.Random) -> List[int]:
    unique = list(dict.fromkeys(groups))
    rng.shuffle(unique)
    fold_by_group = {
        group: position % folds for position, group in enumerate(unique)
    }
    return [fold_by_group[group] for group in groups]


def _block_folds(
    coords: List[Optional[Tuple[float, float]]],
    folds: int,
    strategy: str,
    rng: random.Random,
) -> List[int]:
    points = [coord for coord in coords if coord is not None]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    bins = math.ceil(math.sqrt(folds))
    x_span = (max(xs) - min(xs)) or 1.0
    y_span = (max(ys) - min(ys)) or 1.0

    def block_of(coord: Tuple[float, float]) -> Tuple[int, int]:
        bx = int((coord[0] - min(xs)) / x_span * bins)
        by = int((coord[1] - min(ys)) / y_span * bins)
        return (min(bx, bins - 1), min(by, bins - 1))

    blocks = sorted({block_of(point) for point in points})
    if strategy == "block_random":
        rng.shuffle(blocks)
    elif strategy == "block_snake":
        blocks.sort(key=lambda block: (block[1], block[0]))
        ordered: List[Tuple[int, int]] = []
        for row_index in range(bins):
            row_blocks = [block for block in blocks if block[1] == row_index]
            if row_index % 2 == 1:
                row_blocks.reverse()
            ordered.extend(row_blocks)
        blocks = ordered
    else:
        blocks.sort(key=lambda block: (block[1], block[0]))
    fold_by_block = {
        block: position % folds for position, block in enumerate(blocks)
    }
    return [
        fold_by_block[block_of(coord)] if coord is not None else 0
        for coord in coords
    ]


def _int_arg(arguments: Dict[str, Any], key: str, default: int) -> int:
    try:
        return int(arguments.get(key, default))
    except (TypeError, ValueError):
        return default


def register_tools(registry: Any) -> None:
    """Register the supervised-learning tools on a ToolRegistry."""
    registry.register_tool(
        name="assess_classification",
        description=(
            "Confusion matrix and accuracy metrics (overall accuracy, "
            "kappa, producer's/user's accuracy, F1) from reference and "
            "predicted label pairs"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with reference,predicted label pairs, one per row",
                }
            },
            "required": ["data"],
        },
        handler=lambda arguments: assess_classification(arguments.get("data", "")),
    )
    registry.register_tool(
        name="fit_linear_regression",
        description=(
            "Fit an OLS linear regression to a CSV table and report "
            "coefficients, R-squared, RMSE, and MAE"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with a header row of numeric predictors and a response",
                },
                "target": {
                    "type": "string",
                    "description": "Response column name (default: last column)",
                    "default": "",
                },
            },
            "required": ["data"],
        },
        handler=lambda arguments: fit_linear_regression(
            arguments.get("data", ""), arguments.get("target", "")
        ),
    )
    registry.register_tool(
        name="train_random_forest",
        description=(
            "Train a random forest classifier on a CSV table; report "
            "out-of-bag accuracy and permutation importance per predictor"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with numeric predictors and a class-label column",
                },
                "target": {
                    "type": "string",
                    "description": "Class column name (default: last column)",
                    "default": "",
                },
                "n_trees": {
                    "type": "integer",
                    "description": "Number of trees (default 50)",
                    "default": 50,
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum tree depth (default 10)",
                    "default": 10,
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed (default 42)",
                    "default": 42,
                },
            },
            "required": ["data"],
        },
        handler=lambda arguments: train_random_forest(
            arguments.get("data", ""),
            arguments.get("target", ""),
            _int_arg(arguments, "n_trees", 50),
            _int_arg(arguments, "max_depth", 10),
            _int_arg(arguments, "seed", 42),
        ),
    )
    registry.register_tool(
        name="cross_validate",
        description=(
            "Random k-fold cross-validation accuracy for a knn or "
            "random_forest classifier on a CSV table"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with numeric predictors and a class-label column",
                },
                "target": {
                    "type": "string",
                    "description": "Class column name (default: last column)",
                    "default": "",
                },
                "method": {
                    "type": "string",
                    "description": "Classifier: knn or random_forest (default knn)",
                    "default": "knn",
                },
                "folds": {
                    "type": "integer",
                    "description": "Number of folds (default 5)",
                    "default": 5,
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed (default 42)",
                    "default": 42,
                },
            },
            "required": ["data"],
        },
        handler=lambda arguments: cross_validate(
            arguments.get("data", ""),
            arguments.get("target", ""),
            arguments.get("method", "knn"),
            _int_arg(arguments, "folds", 5),
            _int_arg(arguments, "seed", 42),
        ),
    )
    registry.register_tool(
        name="spatial_cross_validate",
        description=(
            "Spatial cross-validation (spatial blocks or leave-location-out) "
            "accuracy for a knn or random_forest classifier on a CSV table "
            "with x/lon and y/lat columns"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with predictors, a class column, and coordinate columns",
                },
                "target": {
                    "type": "string",
                    "description": "Class column name (default: last column)",
                    "default": "",
                },
                "method": {
                    "type": "string",
                    "description": "Classifier: knn or random_forest (default knn)",
                    "default": "knn",
                },
                "folds": {
                    "type": "integer",
                    "description": "Number of folds (default 5)",
                    "default": 5,
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed (default 42)",
                    "default": 42,
                },
                "strategy": {
                    "type": "string",
                    "description": (
                        "block_snake, block_continuous, block_random, or "
                        "leave_location_out (default block_snake)"
                    ),
                    "default": "block_snake",
                },
                "group_column": {
                    "type": "string",
                    "description": "Location column for leave_location_out",
                    "default": "",
                },
            },
            "required": ["data"],
        },
        handler=lambda arguments: spatial_cross_validate(
            arguments.get("data", ""),
            arguments.get("target", ""),
            arguments.get("method", "knn"),
            _int_arg(arguments, "folds", 5),
            _int_arg(arguments, "seed", 42),
            arguments.get("strategy", "block_snake"),
            arguments.get("group_column", ""),
        ),
    )
