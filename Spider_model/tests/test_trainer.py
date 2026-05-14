import pytest
import numpy as np
from spider.trainer import SPIDERTrainer
from spider.gpm import GradientProjectionMemory
from spider.models.fc_network import build_fc_model

def test_trainer_step():
    def model_fn():
        return build_fc_model(10, [5])
        
    gpm = GradientProjectionMemory()
    trainer = SPIDERTrainer(model_fn, gpm, max_epochs=1)
    
    X_l = np.random.randn(50, 10).astype(np.float32)
    y_l = np.random.choice([0.0, 1.0], 50).astype(np.float32)
    
    X_u = np.random.randn(50, 10).astype(np.float32)
    X_v = np.random.randn(20, 10).astype(np.float32)
    y_v = np.random.choice([0.0, 1.0], 20).astype(np.float32)
    
    trainer.train_task(0, X_l, y_l, X_u, X_v, y_v)
    
    assert trainer.prev_model is not None
    assert trainer.buffer.buffer_X is not None
