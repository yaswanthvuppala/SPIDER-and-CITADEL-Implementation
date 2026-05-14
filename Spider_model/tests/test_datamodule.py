import pytest
from spider.dataloaders.nid_datamodule import NIDDataModule

def test_datamodule():
    dm = NIDDataModule("KDDCUP99", labeled_ratio=0.2)
    X, y = dm.generate_mock_data(samples=1000)
    tasks = dm.create_tasks(X, y)
    
    assert len(tasks) == 5
    for task in tasks:
        assert "X_labeled" in task
        assert "X_unlabeled" in task
        assert "test_ds" in task
        assert "cir" in task
