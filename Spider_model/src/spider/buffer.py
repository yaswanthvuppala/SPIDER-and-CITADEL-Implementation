import numpy as np

class UnlabeledBufferMemory:
    def __init__(self, buffer_size: int = 1000):
        self.buffer_size = buffer_size
        self.buffer_X = None
        
    def update(self, X_unlabeled: np.ndarray):
        """Replace buffer with random subset of current task's unlabeled data."""
        if len(X_unlabeled) == 0:
            return
            
        idx = np.random.choice(len(X_unlabeled),
                               min(self.buffer_size, len(X_unlabeled)),
                               replace=False)
        self.buffer_X = X_unlabeled[idx]
        
    def get_data(self):
        return self.buffer_X
