import pytest
import tensorflow as tf
import numpy as np
from spider.gpm import GradientProjectionMemory
from spider.models.fc_network import build_fc_model

def test_gpm_projection():
    model = build_fc_model(10, [5, 5])
    gpm = GradientProjectionMemory(threshold=0.97)
    
    # Mock data
    X = np.random.randn(100, 10).astype(np.float32)
    y = np.random.choice([0.0, 1.0], 100).astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((X, y)).batch(32)
    
    # Update GPM
    gpm.update(model, ds, task_id=1)
    
    assert len(gpm.memory) > 0
    
    # Test projection
    with tf.GradientTape() as tape:
        pred = model(X)
        loss = tf.reduce_mean(pred)
    grads = tape.gradient(loss, model.trainable_variables)
    
    proj_grads = gpm.project_gradients(grads, model)
    assert len(proj_grads) == len(grads)
    
    # Check orthogonality for dense layer kernel
    dense_idx = 0
    for var, grad in zip(model.trainable_variables, proj_grads):
        if "kernel" in var.name and dense_idx in gpm.memory:
            M = gpm.memory[dense_idx]
            g = grad.numpy()
            g_flat = g.reshape(g.shape[0], -1)
            # Dot product should be close to zero
            proj = M.T @ g_flat.T
            assert np.allclose(proj, 0, atol=1e-5)
            dense_idx += 1
