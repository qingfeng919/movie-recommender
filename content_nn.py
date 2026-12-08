"""Content-based two-tower neural recommender in PyTorch (reimplementation of MLS C3W2A2).

User tower and item tower each map a 14-dim content vector to a 32-dim L2-normalized
embedding; the predicted rating is the dot product rescaled to [0.5, 5]. Trained with
MSE on a 90/10 sample split. Also demos Top-N recommendation for existing users and
a synthetic cold-start user.

Usage:  python src/content_nn.py
"""
import csv
import json
import os
import pickle
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

SEED = 42
U_S = 3          # user feature start col (skip user id, rating count, rating ave)
I_S = 3          # item feature start col (skip movie id, year, ave rating)
EMB_DIM = 32
EPOCHS = 30
BATCH_SIZE = 1024
LR = 5e-3
TEST_RATIO = 0.1
RATING_MIN, RATING_MAX = 0.5, 5.0
GENRES = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
          "Documentary", "Drama", "Fantasy", "Horror", "Mystery", "Romance",
          "Sci-Fi", "Thriller"]

torch.manual_seed(SEED)
np.random.seed(SEED)


def load_content_data():
    item_train = np.loadtxt(os.path.join(DATA_DIR, "content_item_train.csv"), delimiter=",")
    user_train = np.loadtxt(os.path.join(DATA_DIR, "content_user_train.csv"), delimiter=",")
    y_train = np.loadtxt(os.path.join(DATA_DIR, "content_y_train.csv"), delimiter=",")
    item_vecs = np.loadtxt(os.path.join(DATA_DIR, "content_item_vecs.csv"), delimiter=",")
    with open(os.path.join(DATA_DIR, "content_user_to_genre.pickle"), "rb") as f:
        user_to_genre = pickle.load(f)
    movie_dict = defaultdict(dict)
    with open(os.path.join(DATA_DIR, "content_movie_list.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    for line in rows[1:]:
        mid = int(line[0])
        movie_dict[mid]["title"] = line[1]
        movie_dict[mid]["genres"] = line[2]
    return item_train, user_train, y_train, item_vecs, movie_dict, user_to_genre


class Tower(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, EMB_DIM),
        )

    def forward(self, x):
        return nn.functional.normalize(self.net(x), dim=1)


class TwoTower(nn.Module):
    def __init__(self, u_dim, i_dim):
        super().__init__()
        self.user_tower = Tower(u_dim)
        self.item_tower = Tower(i_dim)

    def forward(self, u, i):
        vu = self.user_tower(u)
        vi = self.item_tower(i)
        dot = (vu * vi).sum(dim=1, keepdim=True)          # [-1, 1]
        return (dot + 1.0) / 2.0                           # scaled to [0, 1]


def to_rating(score01):
    return score01 * (RATING_MAX - RATING_MIN) + RATING_MIN


def rmse01(pred01, y01):
    return float(np.sqrt(np.mean((to_rating(pred01) - to_rating(y01)) ** 2)))


def main():
    t0 = time.time()
    item_train, user_train, y_train, item_vecs, movie_dict, user_to_genre = load_content_data()
    n = len(y_train)
    print(f"samples={n}, user feats={user_train[:, U_S:].shape[1]}, "
          f"item feats={item_train[:, I_S:].shape[1]}, catalog={len(item_vecs)}")

    # 90/10 sample split
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_test = int(n * TEST_RATIO)
    te, tr = perm[:n_test], perm[n_test:]

    # standardize features with train-split statistics only
    u_mean, u_std = user_train[tr, U_S:].mean(0), user_train[tr, U_S:].std(0) + 1e-8
    i_mean, i_std = item_train[tr, I_S:].mean(0), item_train[tr, I_S:].std(0) + 1e-8
    U = torch.tensor((user_train[:, U_S:] - u_mean) / u_std, dtype=torch.float32)
    I = torch.tensor((item_train[:, I_S:] - i_mean) / i_std, dtype=torch.float32)
    y = torch.tensor((y_train - RATING_MIN) / (RATING_MAX - RATING_MIN),
                     dtype=torch.float32).reshape(-1, 1)

    model = TwoTower(U.shape[1], I.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    tr_t = torch.tensor(tr)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss, nb = 0.0, 0
        for s in range(0, len(tr), BATCH_SIZE):
            idx = tr_t[s:s + BATCH_SIZE]
            pred = model(U[idx], I[idx])
            loss = loss_fn(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            nb += 1
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                tr_rmse = rmse01(model(U[tr_t], I[tr_t]).numpy().ravel(),
                                 y[tr_t].numpy().ravel())
                te_idx = torch.tensor(te)
                te_rmse = rmse01(model(U[te_idx], I[te_idx]).numpy().ravel(),
                                 y[te_idx].numpy().ravel())
            print(f"epoch {epoch:3d}  loss {epoch_loss / nb:.4f}  "
                  f"train RMSE {tr_rmse:.4f}  val RMSE {te_rmse:.4f}")

    # final metrics
    model.eval()
    with torch.no_grad():
        tr_rmse = rmse01(model(U[tr_t], I[tr_t]).numpy().ravel(), y[tr_t].numpy().ravel())
        te_idx = torch.tensor(te)
        te_rmse = rmse01(model(U[te_idx], I[te_idx]).numpy().ravel(), y[te_idx].numpy().ravel())

    # scaled catalog item features for recommendation
    IV = torch.tensor((item_vecs[:, I_S:] - i_mean) / i_std, dtype=torch.float32)

    def recommend(user_feat17, topn=10, exclude_ids=()):
        """Predict over the whole catalog for one 17-dim user vector."""
        uf = torch.tensor((user_feat17[U_S:] - u_mean) / u_std, dtype=torch.float32)
        with torch.no_grad():
            vu = nn.functional.normalize(model.user_tower(uf.unsqueeze(0)), dim=1)
            vi = nn.functional.normalize(model.item_tower(IV), dim=1)
            dot = (vu @ vi.T).numpy().ravel()
        scores = to_rating((dot + 1.0) / 2.0)
        order = np.argsort(-scores)
        recs, seen = [], set(exclude_ids)
        for r in order:
            mid = int(item_vecs[r, 0])
            if mid in seen:
                continue
            seen.add(mid)
            recs.append({"movie_id": mid, "pred_rating": round(float(scores[r]), 2),
                         "title": movie_dict[mid]["title"],
                         "genres": movie_dict[mid]["genres"]})
            if len(recs) == topn:
                break
        return recs

    # demo 1: three existing users with the most ratings in the dataset
    demo_users = []
    seen_uids = []
    for row in user_train:
        uid = int(row[0])
        if uid not in seen_uids:
            seen_uids.append(uid)
        if len(seen_uids) >= 200:
            break
    top_uids = sorted(seen_uids,
                      key=lambda u: -len(user_to_genre.get(u, {}).get("movies", {})))[:3]
    for uid in top_uids:
        row = user_train[np.where(user_train[:, 0] == uid)[0][0]]
        rated = list(user_to_genre[uid]["movies"].keys())
        demo_users.append({
            "user_id": uid, "n_rated": len(rated),
            "top10": recommend(row, exclude_ids=rated),
        })
        print(f"\nuser {uid} (rated {len(rated)} movies), top-3 recommendations:")
        for d in demo_users[-1]["top10"][:3]:
            print(f"  {d['pred_rating']:.2f}  {d['title']}  [{d['genres']}]")

    # demo 2: cold-start — a brand-new user rates a handful of movies
    new_ratings = {  # movie_id: rating  (well-known titles present in the catalog)
        2571: 5.0,   # Matrix, The
        2959: 5.0,   # Fight Club
        1200: 4.5,   # Aliens
        1210: 4.0,   # Star Wars: Episode VI - Return of the Jedi
    }
    genre_sum, genre_cnt = defaultdict(float), defaultdict(int)
    id_to_row = {int(item_vecs[r, 0]): r for r in range(len(item_vecs))}
    for mid, rating in new_ratings.items():
        if mid not in id_to_row:
            continue
        gvec = item_vecs[id_to_row[mid], I_S:]
        for g in np.where(gvec == 1)[0]:
            genre_sum[g] += rating
            genre_cnt[g] += 1
    cold = np.zeros(17)
    cold[1] = len(new_ratings)
    cold[2] = float(np.mean(list(new_ratings.values())))
    for g in range(14):
        cold[U_S + g] = genre_sum[g] / genre_cnt[g] if genre_cnt[g] else 0.0
    cold_recs = recommend(cold, exclude_ids=list(new_ratings.keys()))
    print("\ncold-start user (rated Matrix/Fight Club/Aliens/Star Wars), top-3:")
    for d in cold_recs[:3]:
        print(f"  {d['pred_rating']:.2f}  {d['title']}  [{d['genres']}]")

    metrics = {
        "model": "content_based_two_tower_pytorch",
        "tower": "Linear(14,256)-ReLU-Linear(256,128)-ReLU-Linear(128,32), L2-norm, dot",
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
        "n_samples": int(n), "n_train": int(len(tr)), "n_val": int(len(te)),
        "train_rmse": round(tr_rmse, 4), "val_rmse": round(te_rmse, 4),
        "runtime_sec": round(time.time() - t0, 1),
        "demo_existing_users": demo_users,
        "demo_cold_start": {"seed_ratings": new_ratings, "top10": cold_recs},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    torch.save({"model_state": model.state_dict(),
                "u_mean": u_mean, "u_std": u_std,
                "i_mean": i_mean, "i_std": i_std},
               os.path.join(RESULTS_DIR, "content_nn.pt"))
    with open(os.path.join(RESULTS_DIR, "content_nn_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\ntrain RMSE {tr_rmse:.4f} | val RMSE {te_rmse:.4f} | runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
