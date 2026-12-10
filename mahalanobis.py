import numpy as np


def fit_mahalanobis(normal_train, normal_val):
    mean = normal_train.mean().to_numpy()
    cov = np.cov(normal_train.to_numpy(), rowvar=False)
    precision = np.linalg.inv(cov + 0.01 * np.eye(len(mean)))
    delta = normal_val.to_numpy() - mean
    distances_sq = np.einsum('ij,jk,ik->i', delta, precision, delta)
    return mean, precision, np.sqrt(np.quantile(distances_sq, 0.99))
