"""Behavioral tests for src/data_loading.py.

All data here is SYNTHETIC: a handful of hand-written rows that follow the
E-Commerce Shipping schema. The real dataset is never read or modified; its
validation is reported separately from these unit tests.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config_loader  # noqa: E402
from src.config_loader import ECOMMERCE_SHIPPING_SCHEMA, ConfigurationError, load_config  # noqa: E402
from src.data_loading import (  # noqa: E402
    DatasetValidationError,
    audit_ecommerce_shipping,
    compute_dataset_fingerprint,
    get_dataset_path,
    load_ecommerce_shipping,
    require_file,
    select_lab01_features,
    validate_ecommerce_shipping,
)

SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
TARGET = "Reached.on.Time_Y.N"
HEADER = list(ECOMMERCE_SHIPPING_SCHEMA)
CATEGORICAL = ["Warehouse_block", "Mode_of_Shipment", "Product_importance"]
NUMERICAL = ["Cost_of_the_Product", "Prior_purchases", "Discount_offered", "Weight_in_gms"]
EXCLUDED = ["ID", "Customer_care_calls", "Customer_rating", "Gender"]

# [SYNTHETIC] Not real shipments. IDs 2 and 5 share all selected feature values
# but have different targets (a conflicting combination that must be kept).
#    ID  block mode      calls rating cost prior importance gender discount weight target
SYNTHETIC_ROWS = [
    ["1", "A", "Flight", "4", "2", "177", "3", "low", "F", "44", "1233", "1"],
    ["2", "F", "Ship", "3", "5", "216", "2", "medium", "M", "10", "3088", "0"],
    ["3", "B", "Road", "2", "1", "183", "4", "high", "M", "5", "5000", "0"],
    ["4", "D", "Ship", "5", "3", "150", "2", "medium", "F", "12", "4100", "1"],
    ["5", "F", "Ship", "5", "4", "216", "2", "medium", "F", "10", "3088", "1"],
    ["6", "C", "Flight", "3", "3", "200", "6", "low", "M", "20", "2500", "1"],
]


def csv_text(header: list[str], rows: list[list[str]]) -> str:
    buffer = io.StringIO()
    csv.writer(buffer).writerows([header, *rows])  # CRLF line endings, like the original file
    return buffer.getvalue()


def synthetic_dataframe() -> pd.DataFrame:
    """The synthetic rows with the dtypes load_ecommerce_shipping produces."""
    frame = pd.DataFrame(SYNTHETIC_ROWS, columns=HEADER)
    for column, kind in ECOMMERCE_SHIPPING_SCHEMA.items():
        if kind != "categorical":
            frame[column] = frame[column].astype("int64")
    return frame


@pytest.fixture
def config() -> dict:
    return load_config(SETTINGS_PATH)


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    """A temporary project root with an empty dataset directory."""
    root = (tmp_path / "project").resolve()
    (root / "data" / "ecommerce_shipping").mkdir(parents=True)
    monkeypatch.setattr(config_loader, "get_project_root", lambda: root)
    return root


def write_dataset(root: Path, content: str | bytes) -> Path:
    path = root / "data" / "ecommerce_shipping" / "Train.csv"
    data = content if isinstance(content, bytes) else content.encode("utf-8-sig")  # with BOM, like the original
    path.write_bytes(data)
    return path


def make_directory_link(link: Path, target: Path) -> None:
    """Create a directory symlink, or a junction on Windows without symlink privilege."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError) as error:
        if os.name != "nt":
            pytest.skip(f"symlinks are not supported here: {error}")
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip(f"neither symlinks nor junctions are available: {result.stdout} {result.stderr}")


# ---------------------------------------------------------------------------
# Positive tests
# ---------------------------------------------------------------------------


def test_valid_dataset_loads_with_schema_types(project, config):
    write_dataset(project, csv_text(HEADER, SYNTHETIC_ROWS))

    dataframe = load_ecommerce_shipping(config)

    pd.testing.assert_frame_equal(dataframe, synthetic_dataframe(), check_dtype=False)
    assert dataframe.shape == (6, 12)
    for column, kind in ECOMMERCE_SHIPPING_SCHEMA.items():
        if kind == "categorical":
            assert all(isinstance(v, str) for v in dataframe[column])
        else:
            assert dataframe[column].dtype == "int64"


def test_reordered_columns_are_accepted(project, config):
    order = list(reversed(range(len(HEADER))))
    write_dataset(project, csv_text([HEADER[i] for i in order], [[row[i] for i in order] for row in SYNTHETIC_ROWS]))

    dataframe = load_ecommerce_shipping(config)

    assert list(dataframe.columns) == list(reversed(HEADER))
    pd.testing.assert_frame_equal(dataframe[HEADER], synthetic_dataframe(), check_dtype=False)


def test_valid_number_notations_are_accepted(project, config):
    rows = [row.copy() for row in SYNTHETIC_ROWS]
    rows[0][HEADER.index("Cost_of_the_Product")] = "1.775e2"  # scientific notation, numeric column
    rows[1][HEADER.index("Weight_in_gms")] = "3088.5"  # decimal, numeric column
    rows[2][HEADER.index("Prior_purchases")] = "4.0"  # whole number written as decimal, integer column
    write_dataset(project, csv_text(HEADER, rows))

    dataframe = load_ecommerce_shipping(config)

    assert dataframe.loc[0, "Cost_of_the_Product"] == 177.5
    assert dataframe.loc[1, "Weight_in_gms"] == 3088.5
    assert dataframe["Prior_purchases"].dtype == "int64"


def test_dataset_path_is_resolved_from_the_registry(project, config):
    path = get_dataset_path(config, "ecommerce_shipping")
    assert path == project / "data" / "ecommerce_shipping" / "Train.csv"


def test_fingerprint_is_sha256_of_raw_bytes(tmp_path):
    path = tmp_path / "sample.csv"
    content = b"\xef\xbb\xbfID,value\r\n1,a\r\n"
    path.write_bytes(content)
    assert compute_dataset_fingerprint(path) == hashlib.sha256(content).hexdigest()


def test_fingerprint_matches_for_multi_chunk_files(tmp_path):
    path = tmp_path / "large.bin"
    content = bytes(range(256)) * 9000  # larger than one 1 MiB read chunk
    path.write_bytes(content)
    assert compute_dataset_fingerprint(path) == hashlib.sha256(content).hexdigest()


def test_feature_and_target_extraction(config):
    dataframe = synthetic_dataframe()
    dataframe.index = [10, 20, 30, 40, 50, 60]  # non-default index to check alignment
    original = dataframe.copy(deep=True)

    X, y = select_lab01_features(dataframe, config)

    assert list(X.columns) == CATEGORICAL + NUMERICAL  # categorical first, then numerical, YAML order
    assert X.shape == (6, 7) and y.shape == (6,)
    assert y.name == TARGET and TARGET not in X.columns
    assert not set(EXCLUDED) & set(X.columns)
    assert X.index.equals(dataframe.index) and y.index.equals(dataframe.index)
    pd.testing.assert_frame_equal(X, dataframe[CATEGORICAL + NUMERICAL])  # raw values: not encoded or scaled
    pd.testing.assert_series_equal(y, dataframe[TARGET])
    pd.testing.assert_frame_equal(dataframe, original)  # input not modified
    X.iloc[0, 0] = "changed"
    assert dataframe.loc[10, "Warehouse_block"] == "A"  # X is a copy


def test_audit_counts_and_json_serialization(config):
    dataframe = synthetic_dataframe()
    original = dataframe.copy(deep=True)

    audit = audit_ecommerce_shipping(dataframe, config)

    json.dumps(audit, allow_nan=False)  # strict JSON: no NumPy scalars, NaN or Infinity
    pd.testing.assert_frame_equal(dataframe, original)
    assert audit["row_count"] == 6 and audit["column_count"] == 12
    assert audit["missing_values"]["total"] == 0
    assert audit["duplicates"] == {
        "exact_duplicate_rows": 0,
        "duplicate_ids": 0,
        "rows_sharing_selected_features": 2,
        "shared_selected_feature_combinations": 1,
        "rows_in_conflicting_target_combinations": 2,
        "conflicting_target_combinations": 1,
    }
    target = audit["target_distribution"]
    assert target["counts"] == {"0": 2, "1": 4}
    assert target["majority_class"] == 1 and target["minority_class"] == 0
    assert target["percentages"]["1"] == pytest.approx(400 / 6)
    weight = audit["numerical_summary"]["Weight_in_gms"]
    # Weights sorted: 1233, 2500, 3088, 3088, 4100, 5000 -> median (3088 + 3088) / 2
    assert (weight["min"], weight["max"], weight["median"]) == (1233, 5000, 3088.0)
    block = audit["categorical_summary"]["Warehouse_block"]
    assert block["unique_count"] == 5 and block["frequencies"]["F"] == 2


def test_audit_reports_non_finite_values_as_json_safe(config):
    dataframe = synthetic_dataframe()
    dataframe["Discount_offered"] = dataframe["Discount_offered"].astype(float)
    dataframe.loc[0, "Discount_offered"] = float("inf")
    dataframe.loc[1, "Discount_offered"] = float("nan")

    audit = audit_ecommerce_shipping(dataframe, config)

    json.dumps(audit, allow_nan=False)
    summary = audit["numerical_summary"]["Discount_offered"]
    assert summary["non_finite_count"] == 1 and summary["count"] == 4
    assert audit["missing_values"]["per_column"]["Discount_offered"]["count"] == 1


def test_distinct_ids_with_identical_features_are_preserved(project, config):
    write_dataset(project, csv_text(HEADER, SYNTHETIC_ROWS))

    dataframe = load_ecommerce_shipping(config)

    assert set(dataframe["ID"]) == {1, 2, 3, 4, 5, 6}  # nothing removed


# ---------------------------------------------------------------------------
# Negative tests: file location and path security
# ---------------------------------------------------------------------------


def test_missing_dataset_error_is_actionable(project, config):
    with pytest.raises(FileNotFoundError) as error:
        load_ecommerce_shipping(config)
    message = str(error.value)
    assert "Required dataset file not found" in message
    assert "data/ecommerce_shipping/Train.csv" in message
    assert "not downloaded automatically" in message


def test_directory_instead_of_file_is_rejected(project, config):
    (project / "data" / "ecommerce_shipping" / "Train.csv").mkdir()
    with pytest.raises(DatasetValidationError, match="found a directory"):
        load_ecommerce_shipping(config)


def test_require_file_returns_existing_file(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a\n", encoding="utf-8")
    assert require_file(path) == path


def test_unknown_dataset_name_is_rejected(config):
    with pytest.raises(DatasetValidationError, match="Unknown dataset 'shipments'"):
        get_dataset_path(config, "shipments")


@pytest.mark.parametrize(
    ("dataset_path", "error"),
    [
        ("/etc/Train.csv", ConfigurationError),  # absolute POSIX path
        ("C:\\data\\Train.csv", ConfigurationError),  # absolute Windows path
        ("\\\\server\\share\\Train.csv", ConfigurationError),  # UNC path
        ("data/../../Train.csv", ConfigurationError),  # project root traversal
        ("labs/Train.csv", DatasetValidationError),  # inside project, outside dataset directory
        ("data", DatasetValidationError),  # the dataset directory itself
    ],
)
def test_unsafe_dataset_paths_are_rejected(project, config, dataset_path, error):
    config["data"]["ecommerce_shipping"] = dataset_path
    with pytest.raises(error):
        get_dataset_path(config, "ecommerce_shipping")


def test_symlink_to_project_file_outside_dataset_directory_is_rejected(project, config):
    # data/ecommerce_shipping -> labs/hidden: still inside the project root,
    # so only the dataset-directory containment check can catch it.
    (project / "data" / "ecommerce_shipping").rmdir()
    hidden = project / "labs" / "hidden"
    hidden.mkdir(parents=True)
    write = hidden / "Train.csv"
    write.write_text(csv_text(HEADER, SYNTHETIC_ROWS), encoding="utf-8-sig")
    make_directory_link(project / "data" / "ecommerce_shipping", hidden)

    with pytest.raises(DatasetValidationError, match="outside the dataset directory"):
        get_dataset_path(config, "ecommerce_shipping")


def test_symlink_escaping_project_root_is_rejected(project, config, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / "data" / "ecommerce_shipping").rmdir()
    make_directory_link(project / "data" / "ecommerce_shipping", outside)

    with pytest.raises(ConfigurationError, match="outside the project root"):
        get_dataset_path(config, "ecommerce_shipping")


# ---------------------------------------------------------------------------
# Negative tests: CSV structure and contents (through load_ecommerce_shipping)
# ---------------------------------------------------------------------------


def _set(row_index: int, column: str, value: str):
    def mutate(header, rows):
        rows[row_index][header.index(column)] = value
        return header, rows

    return mutate


def _without_column(column: str):
    def mutate(header, rows):
        index = header.index(column)
        return header[:index] + header[index + 1 :], [row[:index] + row[index + 1 :] for row in rows]

    return mutate


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_without_column("Gender"), "Missing required column\\(s\\): Gender"),
        (lambda h, r: (h + ["Carrier"], [row + ["X"] for row in r]), "Unexpected column\\(s\\): Carrier"),
        (lambda h, r: (["Warehouse_block" if c == "Gender" else c for c in h], r), "Duplicate column names"),
        (_set(0, TARGET, ""), "Missing values are not allowed.*Reached.on.Time_Y.N=1"),
        (_set(0, TARGET, "2"), "only 0 \\(On Time\\) and 1 \\(Late Delivery\\); found \\[2\\]"),
        (_set(0, TARGET, "0.5"), "'Reached.on.Time_Y.N' must contain whole numbers"),
        (_set(0, TARGET, "yes"), "'Reached.on.Time_Y.N' contains a non-numeric value 'yes'"),
        (lambda h, r: (h, [row[:-1] + ["1"] for row in r]), "must contain both classes"),
        (_set(2, "Weight_in_gms", "heavy"), "'Weight_in_gms' contains a non-numeric value 'heavy' at CSV line 4"),
        (_set(0, "Weight_in_gms", "nan"), "'Weight_in_gms' contains a non-numeric value 'nan'"),
        (_set(0, "Weight_in_gms", ""), "Missing values are not allowed.*Weight_in_gms=1"),
        (_set(0, "Discount_offered", "inf"), "'Discount_offered' contains 1 non-finite"),
        (_set(0, "Discount_offered", "-inf"), "'Discount_offered' contains 1 non-finite"),
        (_set(0, "Prior_purchases", "inf"), "'Prior_purchases' contains 1 non-finite"),
        (_set(0, "Prior_purchases", "2.5"), "'Prior_purchases' must contain whole numbers"),
        (_set(0, "Prior_purchases", "True"), "'Prior_purchases' contains a non-numeric value 'True'"),
        (_set(0, "Mode_of_Shipment", ""), "'Mode_of_Shipment' must contain non-empty strings"),
        (_set(0, "Mode_of_Shipment", "   "), "'Mode_of_Shipment' must contain non-empty strings"),
        (_set(1, "ID", "1"), "'ID' must be unique; found 1 duplicate"),
        (lambda h, r: (h, r + [r[0].copy()]), "1 exact duplicate row"),
    ],
)
def test_invalid_dataset_contents_are_rejected(project, config, mutate, message):
    header, rows = mutate(HEADER.copy(), [row.copy() for row in SYNTHETIC_ROWS])
    write_dataset(project, csv_text(header, rows))
    with pytest.raises(DatasetValidationError, match=message):
        load_ecommerce_shipping(config)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "Dataset file is empty"),
        (",".join(HEADER) + "\r\n", "header but no records"),
        (csv_text(HEADER, SYNTHETIC_ROWS) + "7,A,Ship,3\r\n", "Malformed CSV at line 8: expected 12 fields, found 4"),
        (csv_text(HEADER, SYNTHETIC_ROWS) + ",".join(SYNTHETIC_ROWS[0] + ["extra"]) + "\r\n", "expected 12 fields, found 13"),
        (csv_text(HEADER, SYNTHETIC_ROWS[:3]) + "\r\n" + csv_text(HEADER, SYNTHETIC_ROWS[3:]).split("\r\n", 1)[1], "found 0"),
        (csv_text(HEADER, SYNTHETIC_ROWS) + '7,"A,Ship\r\n', "Malformed CSV"),
        (b"\xef\xbb\xbf" + csv_text(HEADER, SYNTHETIC_ROWS).encode() + b"7,\xff\r\n", "not valid UTF-8"),
    ],
    ids=["empty", "header-only", "short-row", "long-row", "blank-line", "unterminated-quote", "invalid-utf8"],
)
def test_malformed_csv_files_are_rejected(project, config, content, message):
    write_dataset(project, content)
    with pytest.raises(DatasetValidationError, match=message):
        load_ecommerce_shipping(config)


# ---------------------------------------------------------------------------
# Negative tests: DataFrame-level contract (validate_ecommerce_shipping)
# ---------------------------------------------------------------------------


def _frame_with(column: str, values) -> pd.DataFrame:
    frame = synthetic_dataframe()
    frame[column] = values
    return frame


@pytest.mark.parametrize(
    ("frame_factory", "message"),
    [
        (lambda: synthetic_dataframe().iloc[0:0], "no records"),
        (lambda: pd.concat([synthetic_dataframe(), synthetic_dataframe()[["Gender"]]], axis=1), "Duplicate column"),
        (lambda: _frame_with("Prior_purchases", [True, False, True, True, False, True]), "'Prior_purchases' must be numeric"),
        (lambda: _frame_with(TARGET, [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]), "'Reached.on.Time_Y.N' must have an integer dtype"),
        (lambda: _frame_with("Gender", [1, 2, 1, 2, 1, 2]), "'Gender' must contain non-empty strings"),
        (lambda: _frame_with("Cost_of_the_Product", [1.0, float("nan"), 3.0, 4.0, 5.0, 6.0]), "Cost_of_the_Product=1"),
        (lambda: _frame_with("Cost_of_the_Product", [1.0, float("-inf"), 3.0, 4.0, 5.0, 6.0]), "non-finite"),
    ],
    ids=["empty", "duplicate-column", "boolean-numeric", "float-target", "non-string-category", "nan", "infinity"],
)
def test_invalid_dataframes_are_rejected(config, frame_factory, message):
    with pytest.raises(DatasetValidationError, match=message):
        validate_ecommerce_shipping(frame_factory(), config)


def test_valid_synthetic_dataframe_passes_validation(config):
    validate_ecommerce_shipping(synthetic_dataframe(), config)


# ---------------------------------------------------------------------------
# Negative tests: feature selection guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("column", "destination"),
    [
        ("Gender", "categorical"),
        ("Customer_rating", "numerical"),
        ("Customer_care_calls", "numerical"),
        ("ID", "numerical"),
        (TARGET, "numerical"),
    ],
)
def test_selection_cannot_bypass_the_feature_contract(config, column, destination):
    # The dictionary is changed after load_config(), so selection must re-validate it.
    features = config["lab01"]["features"]
    if column in features["excluded"]:
        features["excluded"].remove(column)
    features[destination].append(column)
    with pytest.raises(ConfigurationError, match="lab01.features"):
        select_lab01_features(synthetic_dataframe(), config)


def test_selection_rejects_a_changed_target(config):
    config["lab01"]["target"] = "Customer_rating"
    with pytest.raises(ConfigurationError, match="lab01.target"):
        select_lab01_features(synthetic_dataframe(), config)


def test_selection_follows_yaml_feature_order(config):
    features = config["lab01"]["features"]
    features["categorical"].reverse()
    features["numerical"].reverse()
    X, _ = select_lab01_features(synthetic_dataframe(), config)
    assert list(X.columns) == CATEGORICAL[::-1] + NUMERICAL[::-1]


def test_missing_feature_column_is_rejected_at_selection(config):
    with pytest.raises(DatasetValidationError, match="Missing column\\(s\\) for LAB01 features: Weight_in_gms"):
        select_lab01_features(synthetic_dataframe().drop(columns="Weight_in_gms"), config)
