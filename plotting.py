"""Plotting functions for Exercise Sheet 04. All functions are provided, you do not need to edit this file.

All plots are saved to the folder plots/ next to this file.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a5cc2"]


def _save(fig, filename):
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, filename)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {path}")


def plot_naive_bayes_2d(X, y, flipper_grid, mass_grid, scores, posteriors, x_new, x_small, class_names,
                        filename="1_naive_bayes.pdf"):
    """Naive Bayes with two features (Task 1.2): the predicted species as colored regions, the decision boundary
    (dashed), the contour lines of the log scores s_c(x) of every species (labeled with the number of standard
    deviations to the mean), the training penguins, the new penguin x* (star) and the small penguin (diamond).

    X: training inputs of shape (N, 2), y: training labels of shape (N,), flipper_grid, mass_grid: meshgrid of shape
    (G2, G1), scores, posteriors: shape (G2 * G1, C) on the flattened grid, x_new, x_small: inputs of shape (2,)
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))

    predicted = np.argmax(posteriors, axis=1).reshape(flipper_grid.shape)
    ax.contourf(flipper_grid, mass_grid, predicted, levels=np.arange(len(class_names) + 1) - 0.5,
                colors=COLORS[:len(class_names)], alpha=0.15)
    ax.contour(flipper_grid, mass_grid, predicted, levels=np.arange(len(class_names) - 1) + 0.5, colors="black",
               linestyles="--", linewidths=1.5)

    n_std = np.array([5, 4, 3, 2, 1])  # contour lines s_c(x) = max_x s_c(x) - n^2 / 2: n standard deviations
    for c, name in enumerate(class_names):
        score = scores[:, c].reshape(flipper_grid.shape)
        lines = ax.contour(flipper_grid, mass_grid, score, levels=score.max() - n_std ** 2 / 2, colors=COLORS[c],
                           linestyles="solid",
                           linewidths=1)
        ax.clabel(lines, fmt={level: f"{n}$\\sigma$" for level, n in zip(lines.levels, n_std)}, fontsize="x-small")
        ax.scatter(X[y == c, 0], X[y == c, 1], s=60, color=COLORS[c], edgecolor="black", zorder=3, label=name)

    ax.scatter(*x_new, marker="*", s=250, color="white", edgecolor="black", zorder=4, label="new penguin $x^*$")
    ax.scatter(*x_small, marker="D", s=70, color="white", edgecolor="black", zorder=4, label="small penguin")
    ax.plot([], [], color="black", linestyle="--", label="decision boundary")

    ax.set_xlabel("flipper length $x_1$ (mm)")
    ax.set_ylabel("body mass $x_2$ (kg)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small", loc="upper left", framealpha=1)

    _save(fig, filename)


def plot_kmeans_2d(X, y, results, x_new, class_names, filename="2_kmeans.pdf"):
    """k-means with two features for several numbers of clusters K (Task 2.1). One panel per K: the predicted species
    as colored regions, the cluster boundaries (dashed), the training penguins (colored by their species), the
    centroids (crosses) and the new penguins (star: x*, diamond: small penguin).

    X: training inputs of shape (N, 2), y: training labels of shape (N,), results: dict {K: (centroids of shape (K, 2),
    species of every cluster of shape (K,))}, x_new: new penguins of shape (2, 2) (small penguin, x*)
    """
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.5), sharey=True, squeeze=False)

    flipper_grid, mass_grid = np.meshgrid(np.linspace(150, 240, 300), np.linspace(1, 6.5, 300))
    grid = np.column_stack([flipper_grid.ravel(), mass_grid.ravel()])
    for ax, (K, (centroids, mapping)) in zip(axes[0], results.items()):
        cluster = np.argmin(np.sum((grid[:, None, :] - centroids[None, :, :]) ** 2, axis=2), axis=1)  # nearest centroid
        cluster = cluster.reshape(flipper_grid.shape)

        ax.contourf(flipper_grid, mass_grid, mapping[cluster], levels=np.arange(len(class_names) + 1) - 0.5,
                    colors=COLORS[:len(class_names)], alpha=0.15)
        if K > 1:
            ax.contour(flipper_grid, mass_grid, cluster, levels=np.arange(K - 1) + 0.5, colors="gray",
                       linestyles="--", linewidths=1)

        for c, name in enumerate(class_names):
            ax.scatter(X[y == c, 0], X[y == c, 1], s=60, color=COLORS[c], edgecolor="black", zorder=3, label=name)
        ax.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=180, color="black", zorder=4, label="centroids")
        ax.scatter(*x_new[1], marker="*", s=250, color="white", edgecolor="black", zorder=4, label="new penguin $x^*$")
        ax.scatter(*x_new[0], marker="D", s=70, color="white", edgecolor="black", zorder=4, label="small penguin")

        ax.set_title(f"$K = {K}$")
        ax.set_xlabel("flipper length $x_1$ (mm)")
        ax.grid(True, alpha=0.3)

    axes[0, 0].set_ylabel("body mass $x_2$ (kg)")
    axes[0, 0].legend(fontsize="small", loc="upper left", framealpha=1)

    _save(fig, filename)


def plot_penguins(X, y_true, y_nb, y_km, feature_names, class_names, filename="3_penguins.pdf"):
    """Test penguins in the plane of two (standardized) features, colored by the true species, the naive Bayes
    prediction and the k-means prediction. Wrong predictions are marked with black crosses (Task 3)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)

    titles = ["true species", "naive Bayes", "k-means"]
    for ax, labels, title in zip(axes, (y_true, y_nb, y_km), titles):
        for c, name in enumerate(class_names):
            ax.scatter(X[labels == c, 0], X[labels == c, 1], s=15, color=COLORS[c], label=name)

        wrong = labels != y_true
        ax.scatter(X[wrong, 0], X[wrong, 1], marker="x", s=50, color="black",
                   label=f"wrong ({wrong.sum()})" if wrong.any() else None)

        ax.set_title(title)
        ax.set_xlabel(feature_names[0])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize="small")

    axes[0].set_ylabel(feature_names[1])

    _save(fig, filename)


def plot_confusion_matrices(matrices, class_names, filename="3_confusion_matrices.pdf"):
    """Confusion matrices (rows: true species, columns: predicted species) on the test set (Task 3).

    matrices: dict {method name: confusion matrix of shape (C, C)}
    """
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.5 * len(matrices), 4))

    for ax, (name, matrix) in zip(np.atleast_1d(axes), matrices.items()):
        ax.imshow(matrix, cmap="Blues")
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, matrix[i, j], ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")

        ax.set_title(name)
        ax.set_xticks(range(len(class_names)), class_names)
        ax.set_yticks(range(len(class_names)), class_names)
        ax.set_xlabel("predicted species")
        ax.set_ylabel("true species")

    _save(fig, filename)
