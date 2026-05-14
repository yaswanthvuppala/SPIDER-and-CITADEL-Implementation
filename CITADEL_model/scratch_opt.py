import time
import numpy as np
from scipy.optimize import minimize
from citadel.cl.memory_manager import kl_divergence_binned

def _weighted_hist(X, weights, bins=20):
    return [np.histogram(X[:, j], bins=bins, weights=weights, density=False)[0] for j in range(X.shape[1])]

def test_opt(m):
    print(f"Testing m={m}")
    X_new = np.random.rand(m, 31)
    M_temp = np.random.rand(100, 31)
    
    t0 = time.time()
    def objective(w):
        nh = _weighted_hist(X_new, w, 20)
        mh = _weighted_hist(M_temp, np.ones(len(M_temp))/len(M_temp), 20)
        merged = [(np.array(a)+np.array(b))/2 for a, b in zip(mh, nh)]
        nr = _weighted_hist(X_new, np.ones(m)/m, 20)
        return sum(kl_divergence_binned(a, b) for a, b in zip(nr, merged))
        
    try:
        res = minimize(objective, np.ones(m)/m, bounds=[(0.0,1.0)]*m, method="L-BFGS-B", options={"maxiter": 2})
        print(f"  Done in {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"  Failed: {e}")

test_opt(100)
test_opt(500)
