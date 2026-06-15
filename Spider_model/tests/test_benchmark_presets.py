from pathlib import Path

import pandas as pd

from shared.preprocessing.nid_datasets import KDDCUP99_COLUMNS, load_benchmark_split


def _write_kdd_file(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(map(str, row)) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _kdd_row(protocol: str, service: str, flag: str, label: str, offset: int) -> list[object]:
    values = []
    for column in KDDCUP99_COLUMNS[:-1]:
        if column == "protocol_type":
            values.append(protocol)
        elif column == "service":
            values.append(service)
        elif column == "flag":
            values.append(flag)
        else:
            values.append(offset)
            offset += 1
    values.append(label)
    return values


def test_kddcup99_preset_uses_official_train_and_corrected_test(tmp_path):
    root = tmp_path / "datasets" / "KDDCUP99"
    _write_kdd_file(
        root / "kddcup.data_10_percent" / "kddcup.data_10_percent",
        [
            _kdd_row("tcp", "http", "SF", "normal.", 1),
            _kdd_row("udp", "domain_u", "SF", "smurf.", 2),
            _kdd_row("tcp", "smtp", "REJ", "normal.", 3),
            _kdd_row("icmp", "ecr_i", "SF", "neptune.", 4),
        ],
    )
    _write_kdd_file(
        root / "corrected" / "corrected",
        [
            _kdd_row("tcp", "http", "SF", "normal.", 5),
            _kdd_row("udp", "domain_u", "SF", "smurf.", 6),
        ],
    )

    split = load_benchmark_split("KDDCUP99", dataset_root=tmp_path / "datasets")

    assert split.X_train.shape[0] == 4
    assert split.X_test.shape[0] == 2
    assert split.X_train.shape[1] == split.X_test.shape[1]
    assert split.y_train.tolist() == [0.0, 1.0, 0.0, 1.0]
    assert split.y_test.tolist() == [0.0, 1.0]
    assert any(name.startswith("protocol_type_") for name in split.feature_names)


def test_cicids2017_preset_splits_each_csv_with_cleaned_label_column(tmp_path):
    root = tmp_path / "datasets" / "CICIDS2017"
    root.mkdir(parents=True)
    for i in range(2):
        df = pd.DataFrame(
            {
                " Flow Duration ": [1, 2, 3, 4, 5, 6, 7, 8],
                "Total Fwd Packets": [8, 7, 6, 5, 4, 3, 2, 1],
                " Label ": ["BENIGN", "BENIGN", "DoS", "DoS", "BENIGN", "DoS", "BENIGN", "DoS"],
            }
        )
        df.to_csv(root / f"day_{i}.csv", index=False)

    split = load_benchmark_split("CICIDS2017", dataset_root=tmp_path / "datasets")

    assert split.X_train.shape[0] == 12
    assert split.X_test.shape[0] == 4
    assert split.X_train.shape[1] == split.X_test.shape[1]
    assert set(split.y_train.tolist()) == {0.0, 1.0}
    assert set(split.y_test.tolist()) == {0.0, 1.0}
    assert split.feature_names == ["Flow Duration", "Total Fwd Packets"]
