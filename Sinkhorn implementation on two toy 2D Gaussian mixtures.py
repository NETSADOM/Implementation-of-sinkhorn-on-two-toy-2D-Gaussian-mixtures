import numpy as np
import matplotlib.pyplot as plt

def sample_gaussian_mixture(n_samples, means, covariances, weights, seed=None):
    rng = np.random.default_rng(seed)

    means = np.array(means)
    covariances = np.array(covariances)
    weights = np.array(weights)

    components = rng.choice(
        len(weights),
        size=n_samples,
        p=weights
    )
    samples = []
    for k in components:
        sample = rng.multivariate_normal(
            mean=means[k],
            cov=covariances[k]
        )
        samples.append(sample)

    return np.array(samples)
n = 100
source_means = [
    [-2, -1],
    [ 2,  1]
]
source_covs = [
    [[0.5, 0.0],
     [0.0, 0.5]],

    [[0.5, 0.0],
     [0.0, 0.5]]
]
source_weights = [0.5, 0.5]
target_means = [
    [-1,  2],
    [ 2, -2]
]
target_covs = [
    [[0.5, 0.0],
     [0.0, 0.5]],

    [[0.5, 0.0],
     [0.0, 0.5]]
]
target_weights = [0.5, 0.5]
X = sample_gaussian_mixture(
    n,
    source_means,
    source_covs,
    source_weights,
    seed=0
)
Y = sample_gaussian_mixture(
    n,
    target_means,
    target_covs,
    target_weights,
    seed=1
)
a = np.ones(n) / n
b = np.ones(n) / n
def squared_euclidean_cost(X, Y):
    return np.sum(
        (X[:, None, :] - Y[None, :, :]) ** 2,
        axis=2
    )
C = squared_euclidean_cost(X, Y)
print("Cost matrix shape:", C.shape)
def sinkhorn(a, b, C, epsilon=0.1, n_iters=1000):
    K = np.exp(-C / epsilon)
    u = np.ones_like(a)
    v = np.ones_like(b)
    for iteration in range(n_iters):
        u = a / (K @ v)
        v = b / (K.T @ u)
    P = np.diag(u) @ K @ np.diag(v)
    return P
epsilon = 0.1
P = sinkhorn(
    a,
    b,
    C,
    epsilon=epsilon,
    n_iters=1000
)
print("\nTransport plan shape:", P.shape)

print("Total mass:", P.sum())

print("Source mass error:",
      np.abs(P.sum(axis=1) - a).max())

print("Target mass error:",
      np.abs(P.sum(axis=0) - b).max())
transport_cost = np.sum(P * C)

print("\nTransport cost:", transport_cost)
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    label="Source",
    alpha=0.7
)

plt.scatter(
    Y[:, 0],
    Y[:, 1],
    label="Target",
    alpha=0.7
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Two 2D Gaussian Mixtures")

plt.legend()
plt.axis("equal")
plt.show()