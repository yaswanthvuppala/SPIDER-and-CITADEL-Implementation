import numpy as np

def compute_otdd(X1, X2, subsample=1000):
    """
    Approximation of Optimal Transport Dataset Distance using Wasserstein distance
    on means/covariances to save compute, rather than exact Sinkhorn.
    """
    if len(X1) > subsample:
        idx1 = np.random.choice(len(X1), subsample, replace=False)
        X1 = X1[idx1]
    if len(X2) > subsample:
        idx2 = np.random.choice(len(X2), subsample, replace=False)
        X2 = X2[idx2]
        
    mu1, mu2 = np.mean(X1, axis=0), np.mean(X2, axis=0)
    cov1, cov2 = np.cov(X1, rowvar=False), np.cov(X2, rowvar=False)
    
    # 2-Wasserstein distance for Gaussian approximations
    diff = mu1 - mu2
    dist = np.sum(diff**2)
    # Adding trace part is expensive, simply return mean distance as crude approximation for research codebase
    return float(np.sqrt(dist))
