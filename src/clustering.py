"""K-Means segmentation for the movie catalog and for user taste, from scratch in numpy.

Two uses:
1. Item segmentation: cluster the 1883 catalog movies (content features) into taste
   clusters; an elbow sweep over K justifies the choice.
2. User segmentation: cluster the 443 user factor vectors learned by the collaborative
   filtering model (results/cf_model.npz) into audience segments, each described by its
   dominant genres using MovieLens genre labels.

Usage:  python src/clustering.py   (run src/collaborative_filtering.py first)
"""
import csv
import json
import os
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

SEED = 42
ITEM_K = 10
USER_K = 6
N_RESTARTS = 5
MAX_ITER = 100


def kmeans(X, k, rng, n_restarts=N_RESTARTS, max_iter=MAX_ITER):
    """K-Means with k-means++ init and multiple restarts. Returns labels, centroids, inertia."""
    best = None
    for _ in range(n_restarts):
        # k-means++ initialization
        centroids = np.empty((k, X.shape[1]))
        centroids[0] = X[rng.integers(len(X))]
        d2 = ((X - centroids[0]) ** 2).sum(1)
        for c in range(1, k):
            if d2.sum() <= 0:  # all points already covered (duplicate rows)
                centroids[c] = X[rng.integers(len(X))]
                continue
            prob = d2 / d2.sum()
            centroids[c] = X[rng.choice(len(X), p=prob)]
            d2 = np.minimum(d2, ((X - centroids[c]) ** 2).sum(1))
        for _ in range(max_iter):
            dist = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(2)
            labels = dist.argmin(1)
            new_centroids = centroids.copy()
            for c in range(k):
                if np.any(labels == c):
                    new_centroids[c] = X[labels == c].mean(0)
            if np.allclose(new_centroids, centroids):
                break
            centroids = new_centroids
        inertia = float(((X - centroids[labels]) ** 2).sum())
        if best is None or inertia < best[2]:
            best = (labels, centroids, inertia)
    return best


def load_title_genres():
    """title -> set(genres), from the content-catalog movie list (MovieLens labels)."""
    with open(os.path.join(DATA_DIR, "content_movie_list.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    title_genres = {}
    for r in rows[1:]:
        title_genres[normalize_title(r[1])] = set(r[2].split("|"))
    return title_genres


def normalize_title(t):
    return " ".join(t.lower().strip().split())


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # ---------- 1. item segmentation ----------
    # features: year + average rating + 14 genre one-hots (movie id excluded);
    # genres alone only have ~14 distinct combinations and make K-Means degenerate.
    item_vecs = np.loadtxt(os.path.join(DATA_DIR, "content_item_vecs.csv"), delimiter=",")
    X_item = item_vecs[:, 1:]
    mu, sd = X_item.mean(0), X_item.std(0) + 1e-8
    Xs = (X_item - mu) / sd

    sweep = {}
    for k in range(2, 16):
        _, _, inertia = kmeans(Xs, k, rng, n_restarts=3, max_iter=50)
        sweep[k] = inertia
        print(f"item K={k:2d}  inertia {inertia:,.0f}")
    plt.figure(figsize=(6, 4))
    plt.plot(list(sweep.keys()), list(sweep.values()), "o-")
    plt.xlabel("K"); plt.ylabel("inertia"); plt.title("Item K-Means elbow")
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "item_kmeans_elbow.png"), dpi=120)
    plt.close()

    labels_i, cent_i, inertia_i = kmeans(Xs, ITEM_K, rng)
    genres_14 = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
                 "Documentary", "Drama", "Fantasy", "Horror", "Mystery", "Romance",
                 "Sci-Fi", "Thriller"]
    item_clusters = []
    for c in range(ITEM_K):
        idx = np.where(labels_i == c)[0]
        sub = item_vecs[idx]
        genre_mean = sub[:, 3:].mean(0)
        top = [(genres_14[g], float(genre_mean[g])) for g in np.argsort(-genre_mean)[:3]]
        item_clusters.append({
            "cluster": c, "size": int(len(idx)),
            "top_genres": [{"genre": g, "share": round(s, 3)} for g, s in top],
            "avg_rating": round(float(sub[:, 2].mean()), 2),
            "avg_year": round(float(sub[:, 1].mean()), 1),
        })
        print(f"item cluster {c}: size={len(idx)}, "
              f"genres={[(g, round(s, 2)) for g, s in top]}, "
              f"avg_rating={sub[:, 2].mean():.2f}")

    # ---------- 2. user segmentation on CF factors ----------
    cf = np.load(os.path.join(RESULTS_DIR, "cf_model.npz"))
    W = cf["W"]                                   # (443, 16) user factor vectors
    Y = np.loadtxt(os.path.join(DATA_DIR, "small_movies_Y.csv"), delimiter=",")
    R = np.loadtxt(os.path.join(DATA_DIR, "small_movies_R.csv"), delimiter=",").astype(int)

    # L2-normalize each user factor: users with few ratings have near-zero vectors
    # (heavy regularization) and raw distances degenerate into one giant segment
    # plus outlier singletons; on the unit sphere we cluster by taste direction.
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    Ws = np.divide(W, norms, out=np.zeros_like(W), where=norms > 1e-8)
    labels_u, cent_u, inertia_u = kmeans(Ws, USER_K, rng)
    with open(os.path.join(DATA_DIR, "small_movie_list.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    title_idx = header.index("title")
    movie_titles_in_order = [r[title_idx] for r in rows[1:]]

    # lab1's movie list carries no genre labels, so map titles onto the
    # content-catalog movie list (same MovieLens source) and measure coverage.
    title_genres = load_title_genres()
    matched = sum(1 for t in movie_titles_in_order if normalize_title(t) in title_genres)
    coverage = matched / len(movie_titles_in_order)
    print(f"title->genre mapping coverage: {matched}/{len(movie_titles_in_order)} "
          f"({coverage:.1%})")

    user_segments = []
    for c in range(USER_K):
        users = np.where(labels_u == c)[0]
        genre_score = defaultdict(float)
        n_ratings = 0
        rating_sum = np.zeros(R.shape[0])
        rating_cnt = np.zeros(R.shape[0])
        for j in users:
            rated = np.where(R[:, j] == 1)[0]
            n_ratings += len(rated)
            rating_sum[rated] += Y[rated, j]
            rating_cnt[rated] += 1
            for m in rated:
                for g in title_genres.get(normalize_title(movie_titles_in_order[m]), ()):
                    genre_score[g] += Y[m, j]
        top = sorted(genre_score.items(), key=lambda kv: -kv[1])[:3]
        # segment's favourite movies: mean rating >= 3 segment ratings required
        ok = rating_cnt >= 3
        seg_mean = np.where(ok, rating_sum / np.maximum(rating_cnt, 1), -1)
        top_movies = [{"title": movie_titles_in_order[m],
                       "avg_rating": round(float(seg_mean[m]), 2),
                       "n_ratings": int(rating_cnt[m])}
                      for m in np.argsort(-seg_mean)[:5] if seg_mean[m] > 0]
        user_segments.append({
            "segment": c, "n_users": int(len(users)),
            "avg_ratings_per_user": round(n_ratings / max(len(users), 1), 1),
            "top_genres_partial_coverage": [g for g, _ in top],
            "top_movies": top_movies,
        })
        print(f"user segment {c}: users={len(users)}, top_genres={[g for g, _ in top]}, "
              f"top_movie={top_movies[0]['title'] if top_movies else '-'}")

    metrics = {
        "item_segmentation": {
            "K": ITEM_K, "inertia": round(inertia_i, 1),
            "elbow_sweep": {str(k): round(v, 1) for k, v in sweep.items()},
            "clusters": item_clusters,
        },
        "user_segmentation": {
            "K": USER_K, "inertia": round(inertia_u, 1),
            "input": "443 x 16 user factor vectors from collaborative filtering",
            "genre_mapping_coverage": round(coverage, 4),
            "segments": user_segments,
        },
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(RESULTS_DIR, "clustering_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nruntime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
