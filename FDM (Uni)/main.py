import argparse
import numpy as np
from PIL import Image
import sys
import time

# Distance functions
def euclidean(a, b):
    return np.linalg.norm(a - b)

def manhattan(a, b):
    return np.sum(np.abs(a - b))

def maximum(a, b):
    return np.max(np.abs(a - b))

distance_functions = {
    'euclidean': euclidean,
    'manhattan': manhattan,
    'maximum': maximum
}

# Load Wine Quality dataset
def load_wine_quality():
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError("Install ucimlrepo to load the wine dataset") from exc

    data = fetch_ucirepo(id=186)
    if data is None or data.data is None:
        raise RuntimeError("fetch_ucirepo returned no data (offline or id missing)")
    X = data.data.features
    y = data.data.targets
    y_vec = y.values.ravel() if hasattr(y, "values") else np.asarray(y).ravel()
    return X, y_vec, data.metadata, data.variables


# KNN Classifier
class KNNClassifier:
    def __init__(self, k=3, distance=euclidean):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self.distance = distance
        self._fitted = False

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same length")
        self.X_train = X
        self.y_train = y
        self._fitted = True
        return self

    def predict(self, X):
        if not self._fitted:
            raise RuntimeError("Call fit before predict")
        X = np.asarray(X)
        preds = []
        for x in X:
            dists = np.array([self.distance(x, xi) for xi in self.X_train])
            idx = np.argpartition(dists, self.k - 1)[: self.k]
            votes, counts = np.unique(self.y_train[idx], return_counts=True)
            preds.append(votes[np.argmax(counts)])
        return np.array(preds)

# Train-test split
def _train_test_split_np(X, y, test_size=0.2, seed=42):
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_arr))
    split = int(len(X_arr) * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]
    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx]

# Standardization
def _standardize(train, test):
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1.0
    return (train - mean) / std, (test - mean) / std

# KNN Wine Quality Demo
def run_knn_wine_demo():
    X, y, metadata, variables = load_wine_quality()
    print(metadata)
    print(variables)

    X_train, X_test, y_train, y_test = _train_test_split_np(X, y, test_size=0.2, seed=42)
    X_train, X_test = _standardize(X_train, X_test)

    best = None
    for k in (3, 5, 7, 9, 11):
        clf = KNNClassifier(k=k, distance=euclidean)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = np.mean(preds == y_test)
        if best is None or acc > best[1]:
            best = (k, acc, preds)

    k_best, acc_best, preds_best = best
    print(f"Best k: {k_best}, accuracy: {acc_best:.4f}")
    print("Sample predictions:", preds_best[:10])


def load_iris():
    from sklearn.datasets import load_iris
    data = load_iris()
    return data.data, data.target, "Iris Dataset", data.feature_names


def load_breast_cancer():
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    return data.data, data.target, "Breast Cancer Dataset", data.feature_names


def load_titanic():
    import pandas as pd
    import os
    path = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(path, 'train.csv'))
    
    # Drop non-numeric columns and rows with missing target
    df = df.dropna(subset=['Survived'])
    
    # Select numeric features
    numeric_cols = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
    df_clean = df[numeric_cols + ['Survived']].dropna()
    
    X = df_clean[numeric_cols].values.astype(float)
    y = df_clean['Survived'].values.astype(int)
    return X, y, "Titanic Dataset", numeric_cols

# Comparison Demo
def run_comparison_demo():
    datasets = {
        '1': ('Wine Quality', load_wine_quality),
        '2': ('Iris', load_iris),
        '3': ('Breast Cancer', load_breast_cancer),
        '4': ('Titanic', load_titanic),
    }

    print("Available datasets:")
    for k, (name, _) in datasets.items():
        print(f"{k}: {name}")
    
    choices = input("Choose two datasets (e.g., '1 2'): ").strip().split()
    if len(choices) != 2 or not all(c in datasets for c in choices):
        print("Invalid selection. Exiting.")
        return

    selected = [datasets[c] for c in choices]

    for dataset_name, loader in selected:
        print(f"\n{'='*70}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*70}")

        X, y, title, features = loader()
        X_train, X_test, y_train, y_test = _train_test_split_np(X, y, test_size=0.2, seed=42)
        X_train, X_test = _standardize(X_train, X_test)

        print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        print(f"Features: {X_train.shape[1]}, Classes: {len(np.unique(y_train))}")

        results = {}

        # My KNN implementation
        print("\n--- My KNNClassifier ---")
        best_k, best_acc, best_preds = None, 0, None
        for k in (3, 5, 7, 9):
            clf = KNNClassifier(k=k, distance=euclidean)
            t0 = time.time()
            clf.fit(X_train, y_train)
            train_time = time.time() - t0
            t0 = time.time()
            preds = clf.predict(X_test)
            pred_time = time.time() - t0
            acc = np.mean(preds == y_test)
            if acc > best_acc:
                best_k, best_acc, best_preds = k, acc, preds
            print(f"  k={k}: accuracy={acc:.4f}, train_time={train_time:.4f}s, pred_time={pred_time:.4f}s")
        print(f"  Best: k={best_k}, accuracy={best_acc:.4f}")
        results['My KNN'] = {'accuracy': best_acc, 'preds': best_preds, 'y_test': y_test}

        # sklearn KNN
        print("\n--- sklearn KNeighborsClassifier ---")
        from sklearn.neighbors import KNeighborsClassifier
        best_k_sk, best_acc_sk, best_preds_sk = None, 0, None
        for k in (3, 5, 7, 9):
            clf_sk = KNeighborsClassifier(n_neighbors=k)
            t0 = time.time()
            clf_sk.fit(X_train, y_train)
            train_time = time.time() - t0
            t0 = time.time()
            preds = clf_sk.predict(X_test)
            pred_time = time.time() - t0
            acc = np.mean(preds == y_test)
            if acc > best_acc_sk:
                best_k_sk, best_acc_sk, best_preds_sk = k, acc, preds
            print(f"  k={k}: accuracy={acc:.4f}, train_time={train_time:.4f}s, pred_time={pred_time:.4f}s")
        print(f"  Best: k={best_k_sk}, accuracy={best_acc_sk:.4f}")
        results['sklearn KNN'] = {'accuracy': best_acc_sk, 'preds': best_preds_sk, 'y_test': y_test}

        # Third classifier: LogisticRegression
        print("\n--- sklearn LogisticRegression ---")
        from sklearn.linear_model import LogisticRegression
        clf_lr = LogisticRegression(max_iter=1000, random_state=42)
        t0 = time.time()
        clf_lr.fit(X_train, y_train)
        train_time_lr = time.time() - t0
        t0 = time.time()
        preds_lr = clf_lr.predict(X_test)
        pred_time_lr = time.time() - t0
        acc_lr = np.mean(preds_lr == y_test)
        print(f"  Accuracy: {acc_lr:.4f}, train_time={train_time_lr:.4f}s, pred_time={pred_time_lr:.4f}s")
        results['LogisticRegression'] = {'accuracy': acc_lr, 'preds': preds_lr, 'y_test': y_test}

        # Summary and confusion matrices
        print(f"\n{'='*70}")
        print(f"Summary for {dataset_name}:")
        print(f"{'='*70}")
        for name, data in results.items():
            print(f"{name:25s}: accuracy={data['accuracy']:.4f}")

        print(f"\n{'='*70}")
        print("Confusion Matrices:")
        print(f"{'='*70}")
        for name, data in results.items():
            cm = _confusion_matrix(data['y_test'], data['preds'])
            print(f"\n{name}:")
            print(cm)


def _confusion_matrix(y_true, y_pred):
    classes = np.unique(np.concatenate([y_true, y_pred]))
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for i, true_label in enumerate(classes):
        for j, pred_label in enumerate(classes):
            cm[i, j] = np.sum((y_true == true_label) & (y_pred == pred_label))
    return cm

# K-means implementation
def kmeans(X, k, distance, max_iter=100):
    n_samples, n_features = X.shape
    rng = np.random.default_rng()
    centroids = X[rng.choice(n_samples, k, replace=False)]
    labels = np.zeros(n_samples, dtype=int)
    for it in range(max_iter):
        print(f"K-means: Iteration {it+1}/{max_iter}")
        labels = np.array([
            np.argmin([distance(x, c) for c in centroids]) for x in X
        ])
        new_centroids = np.array([
            X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i]
            for i in range(k)
        ])
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return labels, centroids

# DBSCAN implementation
def dbscan(X, eps, min_samples, distance):
    n = X.shape[0]
    labels = -np.ones(n, dtype=int)
    cluster_id = 0
    visited = np.zeros(n, dtype=bool)
    for i in range(n):
        if i % 1000 == 0:
            print(f"DBSCAN: Processing point {i+1}/{n}")
        if visited[i]:
            continue
        visited[i] = True
        neighbors = [j for j in range(n) if distance(X[i], X[j]) <= eps]
        if len(neighbors) < min_samples:
            labels[i] = -1  # noise
        else:
            labels[i] = cluster_id
            seeds = set(neighbors)
            seeds.discard(i)
            while seeds:
                j = seeds.pop()
                if not visited[j]:
                    visited[j] = True
                    j_neighbors = [k for k in range(n) if distance(X[j], X[k]) <= eps]
                    if len(j_neighbors) >= min_samples:
                        seeds.update(j_neighbors)
                if labels[j] == -1:
                    labels[j] = cluster_id
            cluster_id += 1
    return labels

def segment_image(img, labels, centroids):
    seg_img = np.zeros_like(img)
    for i, c in enumerate(centroids):
        seg_img[labels == i] = c.astype(np.uint8)
    return seg_img

def main():

    print("Image Clustering Tool (K-means / DBSCAN)")
    input_path = input("Enter input image filename: ").strip()
    output_path = input("Enter output image filename: ").strip()

    # Initialize all hyperparameters with defaults
    k = 5
    max_iter = 100
    eps = 5.0
    min_samples = 30

    print("Select algorithm:")
    print("1: K-means")
    print("2: DBSCAN")
    algo_choice = input("Algorithm (1 or 2): ").strip()
    if algo_choice == '1':
        algorithm = 'kmeans'
    elif algo_choice == '2':
        algorithm = 'dbscan'
    else:
        print("Invalid choice. Exiting.")
        sys.exit(1)

    print("Select distance function:")
    for i, key in enumerate(distance_functions.keys(), 1):
        print(f"{i}: {key}")
    dist_choice = input(f"Distance (1-{len(distance_functions)}): ").strip()
    dist_keys = list(distance_functions.keys())
    try:
        distance = distance_functions[dist_keys[int(dist_choice)-1]]
    except Exception:
        print("Invalid distance choice. Exiting.")
        sys.exit(1)

    if algorithm == 'kmeans':
        k_in = input("Number of clusters (k) [5]: ").strip()
        if k_in:
            try:
                k = int(k_in)
            except Exception:
                print("Invalid k. Exiting.")
                sys.exit(1)
        max_iter_in = input("Max iterations [100]: ").strip()
        if max_iter_in:
            try:
                max_iter = int(max_iter_in)
            except Exception:
                print("Invalid max_iter. Exiting.")
                sys.exit(1)
    else:
        eps_in = input("Epsilon (eps) [5.0]: ").strip()
        min_samples_in = input("min_samples [30]: ").strip()
        if eps_in:
            try:
                eps = float(eps_in)
            except Exception:
                print("Invalid eps. Exiting.")
                sys.exit(1)
        if min_samples_in:
            try:
                min_samples = int(min_samples_in)
            except Exception:
                print("Invalid min_samples. Exiting.")
                sys.exit(1)

    # Load image
    img = np.array(Image.open(input_path).convert('RGB'))
    X = img.reshape(-1, 3).astype(float)

    if algorithm == 'kmeans':
        labels, centroids = kmeans(X, k, distance, max_iter)
        seg_img = segment_image(img.reshape(-1, 3), labels, centroids)
        seg_img = seg_img.reshape(img.shape)
    else:
        labels = dbscan(X, eps, min_samples, distance)
        unique_labels = np.unique(labels[labels >= 0])
        centroids = np.array([X[labels == l].mean(axis=0) if np.any(labels == l) else [0,0,0] for l in unique_labels])
        seg_img = np.zeros_like(X)
        for idx, l in enumerate(unique_labels):
            seg_img[labels == l] = centroids[idx]
        seg_img[labels == -1] = [0, 0, 0]
        seg_img = seg_img.reshape(img.shape)

    # Ensure correct type and shape
    seg_img = np.clip(seg_img, 0, 255).astype(np.uint8)
    if seg_img.ndim == 2:
        seg_img = np.stack([seg_img]*3, axis=-1)
    elif seg_img.shape[-1] != 3:
        h, w = img.shape[:2]
        seg_img = seg_img.reshape((h, w, 3))
    Image.fromarray(seg_img, mode='RGB').save(output_path)



if __name__ == '__main__':
    mode = input("Mode (image / knn / compare) [image]: ").strip().lower() or 'image'
    if mode == 'knn':
        run_knn_wine_demo()
    elif mode == 'compare':
        run_comparison_demo()
    else:
        main()
