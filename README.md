# Movie Recommender：召回 + 精排 + 分群的完整推荐系统练习

> A movie recommendation system built from scratch: collaborative-filtering recall
> (numpy), a content-based two-tower ranker (PyTorch), and K-Means taste
> segmentation — evaluated honestly on held-out ratings.
>
> 基于吴恩达《Machine Learning Specialization》(2022) 课程三 Week 2 的两个编程作业
> （协同过滤、神经网络推荐）扩展而成：补上课程作业里没有的**留出测试集、
> 排序指标（Precision@K / Recall@K）、热度基线对比、λ 验证集选择与 K-Means 分群**，
> 组成一个「召回 → 精排 → 分群/冷启动」的完整推荐系统雏形。

## 系统结构

```
                ┌─────────────────────────────────────────────┐
  老用户评分 ──► │ 协同过滤召回 (矩阵分解, numpy 从零实现)        │ ──► Top-N 候选
                └─────────────────────────────────────────────┘
                ┌─────────────────────────────────────────────┐
  内容特征   ──► │ 双塔神经网络精排 (PyTorch, 14→256→128→32)     │ ──► 评分预测 / Top-N
                └─────────────────────────────────────────────┘
                ┌─────────────────────────────────────────────┐
  向量/画像  ──► │ K-Means 分群 (numpy 从零实现)                │ ──► 电影簇 / 用户群 / 冷启动画像
                └─────────────────────────────────────────────┘
```

## 数据（课程公开数据，源自 MovieLens）

| 数据集 | 规模 | 用途 |
|---|---|---|
| `small_movies_Y/R.csv` | 4,778 电影 × 443 用户，39,253 条评分（0.5–5.0） | 协同过滤 |
| `content_user/item_train.csv` | 58,187 条样本，用户/电影各 14 维内容特征 | 双塔神经网络 |
| `content_item_vecs.csv` | 1,883 部电影的内容向量 | 全库召回与分群 |

## 实测结果（本机 CPU，全部脚本可复现）

### 1. 协同过滤召回（`src/collaborative_filtering.py`）

- 按用户 80/20 留出测试集（31,431 训练 / 7,822 测试），另切 10% 验证集选 λ
- λ 扫描：1→20，验证集 RMSE 在 **λ=10** 取最小（0.8733），呈明显 U 形

| 指标 | 本模型 | 热度基线（只按电影平均分排序） |
|---|---|---|
| 测试 RMSE | **0.8647** | 0.9801 |
| Precision@10（评分≥4 为相关） | **0.0217** | 0.0024 |
| Recall@10 | **0.0190** | 0.0013 |

数据非常稀疏（密度约 1.9%），排序指标绝对值不高，但个性化排序是热度基线的 **约 9 倍**。

### 2. 双塔内容精排（`src/content_nn.py`）

- 塔结构：`Linear(14,256)-ReLU-Linear(256,128)-ReLU-Linear(128,32)`，输出 L2 归一化，点积映射到 [0.5,5]
- 90/10 样本留出：**train RMSE 0.8215 / val RMSE 0.8330**（30 epoch，约 19s）
- 支持冷启动：新用户只给 4 条评分（Matrix/Fight Club/Aliens/Star Wars），按类型画像推荐出 Rogue One 等同类型电影

### 3. K-Means 分群（`src/clustering.py`）

- 电影分群 K=10（肘部曲线 `results/item_kmeans_elbow.png`）：簇语义清晰，如
  Comedy 85%/Horror 15%（347 部）、Drama 63%/Mystery 13%（444 部）、纯 Romance（130 部）、纯 Sci-Fi（127 部）
- 用户分群 K=6：对协同过滤学到的 443×16 用户因子做 L2 归一化后聚类，
  规模均衡（46/85/56/81/105/70），各群最爱电影明显不同
  （Lincoln / Day of the Doctor / Memories of Murder 等）
- 工程细节：直接用原始用户向量会因重正则下大量近零向量 + 少数离群用户退化成
  「一个超大群 + 若干单人群」，归一化到单位球面后按口味方向聚类才合理

## 快速开始

```bash
pip install -r requirements.txt
python src/collaborative_filtering.py   # 协同过滤：λ 扫描 + 训练 + 排序评测，约 3 分钟
python src/content_nn.py                # 双塔神经网络：训练 + 老用户/冷启动推荐 demo，约 20 秒
python src/clustering.py                # K-Means 分群（需先跑协同过滤生成 cf_model.npz），约 2 秒
```

各脚本指标写入 `results/`（`*_metrics.json`、`item_kmeans_elbow.png`、模型文件）。

## 目录结构

```
movie-recommender/
├── data/                          # 课程公开数据（MovieLens 子集）
├── src/
│   ├── collaborative_filtering.py # 矩阵分解：代价/梯度/Adam 全部手写，留出评测 + P@K/R@K
│   ├── content_nn.py              # PyTorch 双塔：内容特征 → 32 维向量 → 点积评分
│   └── clustering.py              # K-Means（k-means++ 初始化 + 多次重启）：电影簇与用户群
├── results/                       # 指标 JSON、肘部图、训练好的模型
├── requirements.txt
└── README.md
```

## 与课程作业的差异（我做的扩展）

1. 课程用全部评分训练，本项目按用户留出 20% 做测试集、10% 做验证集，指标为泛化性能
2. 增加 Precision@K / Recall@K 排序评测与热度基线对照
3. λ 不拍脑袋，用验证集扫描选出
4. 课程用 TensorFlow，本项目双塔改用 PyTorch 实现
5. 新增 K-Means 分群模块并处理了单位球面聚类的工程细节
6. 新增冷启动 demo（类型画像 → 全库 Top-N）

## 已知局限与后续方向

- 协同过滤数据稀疏（1.9%），可换 MovieLens-100k/1M 全量数据重训
- 召回与精排目前是两套独立数据/模型，可用同一 MovieLens 数据集打通两阶段
- 可加入 ANN（FAISS）加速双塔全库检索、加入负采样 + BPR 损失做排序导向训练

## 致谢

数据与基线思路来自 Andrew Ng《Machine Learning Specialization》(2022) 课程三 Week 2
编程作业（数据源自 MovieLens），本项目在其基础上独立完成扩展实现与评测。
