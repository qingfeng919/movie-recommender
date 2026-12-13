"""Collaborative filtering (matrix factorization) for movie ratings, from scratch in numpy.

Implements the regularized cost and gradients of Andrew Ng's MLS C3W2A1 and trains
X (movie factors), W (user factors), b (user bias) with a hand-written Adam optimizer.

Unlike the course lab (which trains on all ratings), we hold out 20% of each user's
ratings as a test set and report honest train/test RMSE plus Precision@K / Recall@K.

Usage:  python src/collaborative_filtering.py
"""
import csv
import json
import os
import time

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

SEED = 42
NUM_FEATURES = 16
LAMBDA_GRID = (1.0, 2.0, 5.0, 10.0, 15.0, 20.0)
LR = 0.05
ITERS = 600
VAL_RATIO = 0.1   # carved out of each user's train ratings, used to pick lambda
TEST_RATIO = 0.2
MIN_RATINGS_FOR_TEST = 5
MIN_CANDIDATE_RATINGS = 5  # ranking candidates must have at least this many train ratings
K = 10
RELEVANT_THRESHOLD = 4.0
RATING_MIN, RATING_MAX = 0.5, 5.0


def load_ratings():
    Y = np.loadtxt(os.path.join(DATA_DIR, "small_movies_Y.csv"), delimiter=",")
    R = np.loadtxt(os.path.join(DATA_DIR, "small_movies_R.csv"), delimiter=",").astype(int)
    return Y, R


def load_movie_titles():
    path = os.path.join(DATA_DIR, "small_movie_list.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]
    title_idx = header.index("title")
    return [r[title_idx] for r in data]


def split_per_user(R):
    """Per-user three-way split into fit/val/test indicator matrices.

    val is carved out of the train portion and used only to select lambda;
    the final model is retrained on fit+val and evaluated once on test.
    """
    rng = np.random.default_rng(SEED)
    R_fit = np.zeros_like(R)
    R_val = np.zeros_like(R)
    R_test = np.zeros_like(R)
    n_movies, n_users = R.shape
    for j in range(n_users):
        rated = np.where(R[:, j] == 1)[0]
        if len(rated) < MIN_RATINGS_FOR_TEST:
            R_fit[rated, j] = 1
            continue
        perm = rng.permutation(rated)
        n_test = max(1, int(round(len(rated) * TEST_RATIO)))
        n_val = max(1, int(round(len(rated) * VAL_RATIO)))
        R_test[perm[:n_test], j] = 1
        R_val[perm[n_test:n_test + n_val], j] = 1
        R_fit[perm[n_test + n_val:], j] = 1
    return R_fit, R_val, R_test


def mean_normalize(Y, R_train):
    """Per-movie mean over train ratings only; unseen movies fall back to global mean."""
    cnt = R_train.sum(axis=1)
    global_mean = (Y * R_train).sum() / cnt.sum()
    Ymean = np.where(cnt > 0, (Y * R_train).sum(axis=1) / np.maximum(cnt, 1), global_mean)
    Ynorm = (Y - Ymean[:, None]) * R_train
    return Ynorm, Ymean


def cofi_cost_and_grads(X, W, b, Ynorm, R_train, lambda_):
    """Regularized collaborative filtering cost and gradients (vectorized)."""
    err = (X @ W.T + b[None, :] - Ynorm) * R_train
    J = 0.5 * np.sum(err ** 2) + (lambda_ / 2.0) * (np.sum(X ** 2) + np.sum(W ** 2))
    dX = err @ W + lambda_ * X
    dW = err.T @ X + lambda_ * W
    db = err.sum(axis=0)
    return J, dX, dW, db


class Adam:
    """Minimal Adam optimizer for the three parameter tensors."""

    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


def rmse(pred, Y, R_mask):
    diff = (pred - Y) * R_mask
    return float(np.sqrt(np.sum(diff ** 2) / R_mask.sum()))


def train(X, W, b, Ynorm, R_fit, lambda_, iters, verbose=False):
    opt = Adam([X, W, b], LR)
    for i in range(1, iters + 1):
        J, dX, dW, db = cofi_cost_and_grads(X, W, b, Ynorm, R_fit, lambda_)
        opt.step([dX, dW, db])
        if verbose and (i % 100 == 0 or i == 1):
            print(f"iter {i:4d}  cost {J:,.1f}")
    return X, W, b


def predict(X, W, b, Ymean):
    pred = X @ W.T + b[None, :] + Ymean[:, None]
    return np.clip(pred, RATING_MIN, RATING_MAX)


def precision_recall_at_k(pred, Y, R_train, R_test, k, threshold, min_cand_ratings):
    """Per-user Precision@K / Recall@K. Candidates: movies not in the user's train set
    with at least `min_cand_ratings` train ratings (filters no-signal movies).
    Relevant: test items with true rating >= threshold. Users with no relevant item skipped."""
    candidate_ok = R_train.sum(axis=1) >= min_cand_ratings
    n_movies, n_users = Y.shape
    precisions, recalls = [], []
    for j in range(n_users):
        relevant = set(np.where((R_test[:, j] == 1) & (Y[:, j] >= threshold))[0])
        if not relevant:
            continue
        candidates = np.where((R_train[:, j] == 0) & candidate_ok)[0]
        ranked = candidates[np.argsort(-pred[candidates, j])]
        topk = set(ranked[:k])
        precisions.append(len(topk & relevant) / k)
        recalls.append(len(topk & relevant) / len(relevant))
    return float(np.mean(precisions)), float(np.mean(recalls)), len(precisions)


def init_params(n_movies, n_users, rng):
    X = rng.normal(0, 0.1, size=(n_movies, NUM_FEATURES))
    W = rng.normal(0, 0.1, size=(n_users, NUM_FEATURES))
    b = np.zeros(n_users)
    return X, W, b


def main():
    t0 = time.time()
    Y, R = load_ratings()
    titles = load_movie_titles()
    n_movies, n_users = Y.shape
    R_fit, R_val, R_test = split_per_user(R)
    R_train = ((R_fit + R_val) > 0).astype(int)  # final train = fit + val
    print(f"movies={n_movies}, users={n_users}, ratings={int(R.sum())}, "
          f"fit={int(R_fit.sum())}, val={int(R_val.sum())}, test={int(R_test.sum())}")

    rng = np.random.default_rng(SEED)

    # --- lambda selection on the validation split ---
    Ynorm_fit, _ = mean_normalize(Y, R_fit)
    sweep = []
    for lam in LAMBDA_GRID:
        X, W, b = init_params(n_movies, n_users, rng)
        X, W, b = train(X, W, b, Ynorm_fit, R_fit, lam, ITERS)
        _, Ymean_fit = mean_normalize(Y, R_fit)
        pred_val = predict(X, W, b, Ymean_fit)
        val_rmse = rmse(pred_val, Y, R_val)
        sweep.append({"lambda": lam, "val_rmse": round(val_rmse, 4)})
        print(f"lambda={lam:<5} val RMSE {val_rmse:.4f}")
    best_lambda = min(sweep, key=lambda s: s["val_rmse"])["lambda"]
    print(f"best lambda = {best_lambda}")

    # --- final model on fit+val, evaluated once on test ---
    Ynorm, Ymean = mean_normalize(Y, R_train)
    X, W, b = init_params(n_movies, n_users, rng)
    X, W, b = train(X, W, b, Ynorm, R_train, best_lambda, ITERS, verbose=True)

    pred = predict(X, W, b, Ymean)
    train_rmse = rmse(pred, Y, R_train)
    test_rmse = rmse(pred, Y, R_test)
    p_at_k, r_at_k, n_eval = precision_recall_at_k(
        pred, Y, R_train, R_test, K, RELEVANT_THRESHOLD, MIN_CANDIDATE_RATINGS)

    # Popularity baseline: rank every user by global movie mean rating only.
    pop_pred = np.tile(Ymean[:, None], (1, n_users))
    pop_test_rmse = rmse(pop_pred, Y, R_test)
    pop_p, pop_r, _ = precision_recall_at_k(
        pop_pred, Y, R_train, R_test, K, RELEVANT_THRESHOLD, MIN_CANDIDATE_RATINGS)

    # Demo: top-10 predictions for the most active user, among movies they never rated.
    demo_user = int(np.argmax(R_train.sum(axis=0)))
    unrated = np.where((R[:, demo_user] == 0) & (R_train.sum(axis=1) >= MIN_CANDIDATE_RATINGS))[0]
    ranked = unrated[np.argsort(-pred[unrated, demo_user])][:10]
    demo = [{"rank": r + 1, "pred_rating": round(float(pred[m, demo_user]), 2),
             "title": titles[m]} for r, m in enumerate(ranked)]

    metrics = {
        "model": "collaborative_filtering_matrix_factorization",
        "num_features": NUM_FEATURES, "lr": LR, "iters": ITERS,
        "lambda_sweep": sweep, "best_lambda": best_lambda,
        "n_movies": int(n_movies), "n_users": int(n_users),
        "n_train_ratings": int(R_train.sum()), "n_test_ratings": int(R_test.sum()),
        "train_rmse": round(train_rmse, 4), "test_rmse": round(test_rmse, 4),
        f"precision@{K}": round(p_at_k, 4), f"recall@{K}": round(r_at_k, 4),
        "popularity_baseline": {
            "test_rmse": round(pop_test_rmse, 4),
            f"precision@{K}": round(pop_p, 4), f"recall@{K}": round(pop_r, 4),
        },
        "users_evaluated_ranking": n_eval,
        "relevant_threshold": RELEVANT_THRESHOLD,
        "min_candidate_train_ratings": MIN_CANDIDATE_RATINGS,
        "runtime_sec": round(time.time() - t0, 1),
        "demo_user_index": demo_user,
        "demo_user_n_ratings": int(R[:, demo_user].sum()),
        "demo_top10_unrated": demo,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(os.path.join(RESULTS_DIR, "cf_model.npz"), X=X, W=W, b=b, Ymean=Ymean)
    with open(os.path.join(RESULTS_DIR, "cf_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"\ntrain RMSE {train_rmse:.4f} | test RMSE {test_rmse:.4f} "
          f"(popularity baseline test RMSE {pop_test_rmse:.4f})")
    print(f"Precision@{K} {p_at_k:.4f} | Recall@{K} {r_at_k:.4f} (users: {n_eval})")
    print(f"popularity baseline: P@{K} {pop_p:.4f} | R@{K} {pop_r:.4f}")
    print(f"runtime {time.time() - t0:.1f}s; demo top-3 for user {demo_user}:")
    for d in demo[:3]:
        print(f"  {d['pred_rating']:.2f}  {d['title']}")


if __name__ == "__main__":
    main()
