"""Hold-out evaluation: hide 20% of known ratings, predict them, compare with baselines."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from task2_part1 import load_data
from task2_part2 import predict

KS = [1, 2, 3, 5, 10, 20, 50, 100]
FILLS = [2.5, "mean"]
SEEDS = range(5)


def split(ratings_matrix, test_share=0.2, seed=0):
    """Return a training matrix with hidden ratings and the positions of those ratings."""
    rng = np.random.default_rng(seed)
    rows, cols = np.where(ratings_matrix.notna().values)
    test = rng.permutation(len(rows))[: int(len(rows) * test_share)]
    values = ratings_matrix.values.copy()
    values[rows[test], cols[test]] = np.nan
    train = pd.DataFrame(values, index=ratings_matrix.index, columns=ratings_matrix.columns)
    return train, (rows[test], cols[test])


def rmse(predicted, actual):
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def evaluate(ratings_matrix, seed):
    train, hidden = split(ratings_matrix, seed=seed)
    actual = ratings_matrix.values[hidden]
    known = train.notna().values
    user_mean = np.nanmean(train.values, axis=1)[hidden[0]]
    rows = [("global mean", None, None, rmse(np.nanmean(train.values), actual)),
            ("user mean", None, None, rmse(user_mean, actual))]
    for fill in FILLS:
        for k in KS:
            p = predict(train, k, fill).values
            rows.append((f"SVD, fill={fill}", k, rmse(p[known], train.values[known]), rmse(p[hidden], actual)))
    return pd.DataFrame(rows, columns=["model", "k", "train_rmse", "test_rmse"])


if __name__ == "__main__":
    _, _, ratings_matrix = load_data()
    rm = ratings_matrix.dropna(thresh=50, axis=0).dropna(thresh=50, axis=1)
    print("Matrix:", rm.shape, "known ratings:", int(rm.notna().values.sum()))
    runs = pd.concat([evaluate(rm, s) for s in SEEDS])
    result = runs.groupby(["model", "k"], dropna=False, sort=False).mean().reset_index()
    print(result.round(3).to_string(index=False))

    best = result[result.model == "SVD, fill=mean"]
    plt.figure(figsize=(7, 4))
    plt.plot(best.k, best.train_rmse, "o-", label="Ratings used for fitting")
    plt.plot(best.k, best.test_rmse, "s-", label="Hidden ratings")
    plt.axhline(result.test_rmse[1], color="gray", ls="--", label="Baseline: user mean")
    plt.xscale("log")
    plt.xlabel("Number of components k")
    plt.ylabel("RMSE")
    plt.title("SVD with user-mean fill")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("evaluation.png", dpi=150)
