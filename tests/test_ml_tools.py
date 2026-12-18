import pytest
from humboldt_geoai.ml_tools import (
    assess_classification,
    cross_validate,
    fit_linear_regression,
    spatial_cross_validate,
    train_random_forest,
)
from humboldt_geoai.tool_registry import create_registry

PAIRS = (
    "ref,pred\nforest,forest\nforest,water\nwater,water\n"
    "water,water\nfield,field\nfield,forest"
)

SEPARABLE = "f1,f2,label\n" + "\n".join(
    [f"0.{i},0.{i % 3},a" for i in range(10)]
    + [f"5.{i},5.{i % 3},b" for i in range(10)]
)


def test_assess_classification_overall_accuracy():
    result = assess_classification(PAIRS)
    assert "| Overall accuracy | 0.6667 |" in result


def test_assess_classification_kappa():
    result = assess_classification(PAIRS)
    assert "| Kappa | 0.5000 |" in result


def test_assess_classification_matrix_orientation():
    result = assess_classification(PAIRS)
    assert "| water | 0 | 1 | 2 |" in result


def test_assess_classification_perfect():
    result = assess_classification("a,a\nb,b\na,a")
    assert "| Overall accuracy | 1.0000 |" in result
    assert "| Kappa | 1.0000 |" in result


def test_assess_classification_empty():
    assert "No valid label pairs" in assess_classification("")


def test_fit_linear_regression_exact_fit():
    data = "x1,x2,y\n1,1,3\n2,1,4\n3,2,6\n4,2,7\n5,3,9\n6,3,10"
    result = fit_linear_regression(data)
    assert "| Intercept | 1.000000 |" in result
    assert "| x1 | 1.000000 |" in result
    assert "| R-squared | 1.0000 |" in result


def test_fit_linear_regression_named_target():
    data = "y,x\n2,1\n4,2\n6,3\n8,4"
    result = fit_linear_regression(data, target="y")
    assert "| x | 2.000000 |" in result


def test_train_random_forest_oob_accuracy():
    result = train_random_forest(SEPARABLE, n_trees=15)
    assert "| Out-of-bag accuracy | 1.0000 |" in result


def test_train_random_forest_importance_lists_predictors():
    result = train_random_forest(SEPARABLE, n_trees=15)
    assert "| f1 |" in result
    assert "| f2 |" in result


def test_cross_validate_knn_separable():
    result = cross_validate(SEPARABLE, folds=4)
    assert "| Mean |  |  | 1.0000 |" in result


def test_cross_validate_random_forest_separable():
    result = cross_validate(SEPARABLE, method="random_forest", folds=2)
    assert "1.0000" in result


def test_cross_validate_too_few_samples():
    assert "at least as many samples as folds" in cross_validate(
        "f,label\n1,a\n2,b", folds=5
    )


def test_spatial_cross_validate_leave_location_out():
    rows = ["site,f1,label"]
    for site in ("north", "south"):
        rows.extend(f"{site},0.{i},a" for i in range(5))
        rows.extend(f"{site},5.{i},b" for i in range(5))
    result = spatial_cross_validate(
        "\n".join(rows),
        folds=2,
        strategy="leave_location_out",
        group_column="site",
    )
    assert "| Mean |  |  | 1.0000 |" in result


def test_spatial_cross_validate_blocks():
    rows = ["x,y,f1,label"]
    for x in range(4):
        for y in range(2):
            rows.append(f"{x},{y},0,a")
            rows.append(f"{x},{y},10,b")
    result = spatial_cross_validate(
        "\n".join(rows), folds=2, strategy="block_continuous"
    )
    assert "| Mean |  |  | 1.0000 |" in result


def test_spatial_cross_validate_block_needs_coordinates():
    result = spatial_cross_validate(SEPARABLE, folds=2, strategy="block_snake")
    assert "coordinate columns" in result


def test_supervised_tools_registered():
    registry = create_registry()
    for name in (
        "spectral_indices",
        "principal_components",
        "assess_classification",
        "fit_linear_regression",
        "train_random_forest",
        "cross_validate",
        "spatial_cross_validate",
        "apply_convolution",
        "terrain_parameters",
        "zonal_statistics",
        "lidar_metrics",
    ):
        assert registry.has_tool(name) is True
