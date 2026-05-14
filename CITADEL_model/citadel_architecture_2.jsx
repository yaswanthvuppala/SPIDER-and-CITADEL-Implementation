import { useState } from "react";

const MODULES = [
  {
    id: "data",
    label: "01 — Data Processing",
    color: "#00c2ff",
    icon: "⬡",
    summary: "Ingests raw network intrusion tabular data from six benchmark datasets.",
    details: {
      purpose: "Load, preprocess, normalize, and binarize labels from IoT intrusion datasets. Prepare data for both SSL training and CL task formation.",
      inputs: ["Raw CSV/PCAP network flows", "Feature columns (up to 78 dims)", "Binary labels: 0=benign, 1=attack"],
      outputs: ["Normalized DataFrame", "Train/test splits per concept", "Feature-selected subset DF"],
      algorithms: ["Min-Max / Z-score normalization", "Label binarization", "Stratified train/test split (70/30)"],
      code: `# citadel/data/loader.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

class IntrusionDataLoader:
    def __init__(self, path: str, label_col: str = "Label"):
        self.path = path
        self.label_col = label_col
        self.scaler = MinMaxScaler()

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.path)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        return df

    def preprocess(self, df: pd.DataFrame):
        X = df.drop(columns=[self.label_col])
        y = (df[self.label_col] != "Benign").astype(int)
        X_scaled = self.scaler.fit_transform(X)
        return pd.DataFrame(X_scaled, columns=X.columns), y

    def split(self, X, y, test_size=0.3):
        return train_test_split(X, y, test_size=test_size,
                                stratify=y, random_state=42)`,
      libraries: ["pandas", "numpy", "scikit-learn"],
    },
  },
  {
    id: "feature",
    label: "02 — Feature Selection",
    color: "#7c3aed",
    icon: "◈",
    summary: "PCA-based unsupervised feature ranking — selects top-k=31 features explaining 95% variance.",
    details: {
      purpose: "Reduce dimensionality using PCA loading magnitudes without requiring attack labels. Feeds cleaner data into the tabular-to-image mapper.",
      inputs: ["Normalized benign training data", "Target explained variance ratio (95%)"],
      outputs: ["Ranked feature list", "Filtered dataset D_F with k=31 features"],
      algorithms: ["PCA", "Cumulative explained variance", "Feature ranking via loading magnitudes R(x_i) = Σ|a_j,i|"],
      code: `# citadel/data/feature_selector.py
import numpy as np
from sklearn.decomposition import PCA

class PCAFeatureSelector:
    def __init__(self, variance_threshold=0.95, top_k=31):
        self.variance_threshold = variance_threshold
        self.top_k = top_k
        self.selected_features_ = None

    def fit(self, X_benign: np.ndarray, feature_names: list):
        pca = PCA()
        pca.fit(X_benign)
        # Find M: minimum PCs for 95% variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        M = np.searchsorted(cumvar, self.variance_threshold) + 1
        loadings = np.abs(pca.components_[:M])  # (M, d)
        scores = loadings.sum(axis=0)            # R(x_i)
        ranked_idx = np.argsort(scores)[::-1]
        self.selected_features_ = [feature_names[i]
                                   for i in ranked_idx[:self.top_k]]
        return self

    def transform(self, X: np.ndarray, feature_names: list):
        idx = [feature_names.index(f) for f in self.selected_features_]
        return X[:, idx]`,
      libraries: ["numpy", "scikit-learn"],
    },
  },
  {
    id: "img",
    label: "03 — Tabular→Image Transform",
    color: "#059669",
    icon: "◧",
    summary: "Converts feature vectors into 8×8 grayscale image matrices with spatial structure via DeepInsight + t-SNE.",
    details: {
      purpose: "Establish geometric spatial relationships between features to leverage vision-based MAE capabilities. Maps each tabular row to a pixel matrix D_I.",
      inputs: ["Filtered dataset D_F (31 features)", "Benign training split"],
      outputs: ["Image dataset D_I (N × 8 × 8 grayscale matrices)"],
      algorithms: ["t-SNE (n_components=2)", "Convex hull assignment", "Linear sum assignment (bijection enforcement)", "Pixel normalization [0, 255]"],
      code: `# citadel/data/tabular_to_image.py
import numpy as np
from sklearn.manifold import TSNE
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

class TabularToImageMapper:
    def __init__(self, img_size=8):
        self.img_size = img_size
        self.feature_coords_ = None  # (k, 2) grid coords

    def fit(self, X_benign: np.ndarray):
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        coords_2d = tsne.fit_transform(X_benign.T)  # (k, 2)
        # Normalize to [0, img_size-1] grid
        mn, mx = coords_2d.min(0), coords_2d.max(0)
        norm = (coords_2d - mn) / (mx - mn + 1e-8)
        grid = (norm * (self.img_size - 1)).astype(int)
        # Ensure bijection via linear sum assignment
        self.feature_coords_ = self._resolve_collisions(grid)
        return self

    def _resolve_collisions(self, grid):
        # Build cost matrix and apply Hungarian algorithm
        cost = np.zeros((len(grid), self.img_size ** 2))
        cells = [(r, c) for r in range(self.img_size)
                 for c in range(self.img_size)]
        for i, (gr, gc) in enumerate(grid):
            for j, (cr, cc) in enumerate(cells):
                cost[i, j] = (gr - cr)**2 + (gc - cc)**2
        row_ind, col_ind = linear_sum_assignment(cost)
        return [cells[j] for j in col_ind]

    def transform(self, X: np.ndarray) -> np.ndarray:
        N, k = X.shape
        imgs = np.zeros((N, self.img_size, self.img_size), dtype=np.float32)
        X_norm = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-8)
        X_pix = (X_norm * 255).astype(np.float32)
        for i in range(N):
            for feat_j, (r, c) in enumerate(self.feature_coords_):
                imgs[i, r, c] = X_pix[i, feat_j]
        return imgs`,
      libraries: ["numpy", "scikit-learn", "scipy"],
    },
  },
  {
    id: "mae",
    label: "04 — Masked Autoencoder (MAE)",
    color: "#dc2626",
    icon: "⬟",
    summary: "Conv-based encoder-decoder trained on benign image patches with 75% masking ratio. Extracts latent representations D_L.",
    details: {
      purpose: "Self-supervised pretext task: reconstruct masked image patches. Forces the encoder to learn dense, generalizable benign representations without labels.",
      inputs: ["Benign image dataset D_I (N × 8 × 8)", "Mask ratio = 75%"],
      outputs: ["Trained encoder H", "Latent features D_L (N × d'')"],
      algorithms: ["Convolutional MAE", "Random binary masking (75%)", "MSE loss on masked pixels only", "Adam optimizer, 20 epochs"],
      code: `# citadel/models/mae.py
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── Encoder ─────────────────────────────────────────────
def build_encoder(img_size=8, latent_dim=64):
    inp = keras.Input(shape=(img_size, img_size, 1))
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    z = layers.Dense(latent_dim)(x)            # Bottleneck
    return keras.Model(inp, z, name="encoder")

# ── Decoder ─────────────────────────────────────────────
def build_decoder(img_size=8, latent_dim=64):
    inp = keras.Input(shape=(latent_dim,))
    x = layers.Dense(128, activation="relu")(inp)
    x = layers.Dense(32 * img_size * img_size, activation="relu")(x)
    x = layers.Reshape((img_size, img_size, 32))(x)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    out = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x)
    return keras.Model(inp, out, name="decoder")

# ── Masked Autoencoder ───────────────────────────────────
class MaskedAutoencoder(keras.Model):
    def __init__(self, img_size=8, latent_dim=64, mask_ratio=0.75):
        super().__init__()
        self.img_size = img_size
        self.mask_ratio = mask_ratio
        self.encoder = build_encoder(img_size, latent_dim)
        self.decoder = build_decoder(img_size, latent_dim)

    def generate_mask(self, batch_size):
        total = self.img_size * self.img_size
        num_mask = int(total * self.mask_ratio)
        masks = np.zeros((batch_size, self.img_size, self.img_size, 1),
                         dtype=np.float32)
        for b in range(batch_size):
            idx = np.random.permutation(total)[:num_mask]
            rows, cols = idx // self.img_size, idx % self.img_size
            masks[b, rows, cols, 0] = 1.0
        return tf.constant(masks)   # 1 = masked

    @tf.function
    def call(self, x, training=False):
        B = tf.shape(x)[0]
        mask = tf.numpy_function(
            lambda b: self.generate_mask(b), [B], tf.float32)
        mask.set_shape([None, self.img_size, self.img_size, 1])
        x_masked = x * (1.0 - mask)
        z = self.encoder(x_masked, training=training)
        x_recon = self.decoder(z, training=training)
        # MSE only on masked pixels
        loss = tf.reduce_sum((x_recon - x) ** 2 * mask) / (
               tf.reduce_sum(mask) + 1e-8)
        return loss, z, x_recon

    def train_step(self, data):
        (x,) = data
        with tf.GradientTape() as tape:
            loss, _, _ = self(x, training=True)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_variables))
        return {"masked_mse": loss}

# ── Training helper ──────────────────────────────────────
def train_mae(mae: MaskedAutoencoder, X_img: np.ndarray,
              epochs=20, batch_size=64, lr=1e-3):
    # X_img: (N, H, W) → add channel dim → (N, H, W, 1)
    X = X_img[..., np.newaxis].astype(np.float32) / 255.0
    ds = (tf.data.Dataset.from_tensor_slices((X,))
          .shuffle(len(X)).batch(batch_size).prefetch(2))
    mae.compile(optimizer=keras.optimizers.Adam(lr))
    mae.fit(ds, epochs=epochs, verbose=0)

def extract_latent(mae: MaskedAutoencoder,
                   X_img: np.ndarray) -> np.ndarray:
    X = X_img[..., np.newaxis].astype(np.float32) / 255.0
    return mae.encoder.predict(X, verbose=0)`,
      libraries: ["tensorflow", "numpy"],
    },
  },
  {
    id: "novelty",
    label: "05 — Novelty Detector (LOF)",
    color: "#d97706",
    icon: "◎",
    summary: "Local Outlier Factor trained on benign latent features D_L. Scores test samples as normal or attack.",
    details: {
      purpose: "Classify test inputs using density-based anomaly scoring in the latent space. Avoids global distance bias, works well in compact latent neighbourhoods.",
      inputs: ["Benign latent features D_L_train", "Test latent features D_L_test"],
      outputs: ["Anomaly scores", "Binary predictions (0=benign, 1=attack)"],
      algorithms: ["Local Outlier Factor (k-NN density ratio)", "novelty=True mode for inference on unseen data"],
      code: `# citadel/models/novelty_detector.py
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import precision_score, recall_score, f1_score

class LOFNoveltyDetector:
    def __init__(self, n_neighbors=20, contamination=0.1):
        self.clf = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination,
            novelty=True      # required for predict() on new data
        )

    def fit(self, Z_benign: np.ndarray):
        self.clf.fit(Z_benign)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        # LOF: +1 = inlier (benign), -1 = outlier (attack)
        raw = self.clf.predict(Z)
        return ((raw == -1)).astype(int)  # 1=attack

    def evaluate(self, Z_test, y_true):
        y_pred = self.predict(Z_test)
        return {
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall":    recall_score(y_true, y_pred, zero_division=0),
            "f1":        f1_score(y_true, y_pred, zero_division=0),
        }`,
      libraries: ["scikit-learn", "numpy"],
    },
  },
  {
    id: "concept",
    label: "06 — Concept Creation",
    color: "#0891b2",
    icon: "⬡",
    summary: "K-means clusters benign and attack data into c=5 concepts. Greedy Euclidean matching pairs normal↔attack tasks.",
    details: {
      purpose: "Simulate non-stationary IoT data streams where each 'task' represents a distinct concept/period. Enables structured CL evaluation.",
      inputs: ["Full dataset D (benign + attack)", "Number of concepts c=5"],
      outputs: ["Task list T = [(φ1,γ1), ..., (φ5,γ5)]"],
      algorithms: ["K-Means clustering (separately on benign and attack)", "Centroid Euclidean distance", "Greedy matching (Algorithm 1)"],
      code: `# citadel/cl/concept_creator.py
import numpy as np
from sklearn.cluster import KMeans

class ConceptCreator:
    def __init__(self, n_concepts=5, random_state=42):
        self.c = n_concepts
        self.rs = random_state

    def create(self, X: np.ndarray, y: np.ndarray):
        X_norm = X[y == 0]
        X_anom = X[y == 1]
        phi = self._cluster(X_norm)   # {0..c-1: indices}
        gamma = self._cluster(X_anom)
        return self._match(phi, gamma, X_norm, X_anom)

    def _cluster(self, X):
        km = KMeans(n_clusters=self.c, random_state=self.rs, n_init=10)
        labels = km.fit_predict(X)
        return {i: np.where(labels == i)[0] for i in range(self.c)}

    def _match(self, phi, gamma, X_norm, X_anom):
        tasks, used = [], set()
        for i in range(self.c):
            c_phi = X_norm[phi[i]].mean(0)
            best, best_d = None, np.inf
            for j in range(self.c):
                if j in used: continue
                c_gam = X_anom[gamma[j]].mean(0)
                d = np.linalg.norm(c_phi - c_gam)
                if d < best_d:
                    best_d, best = d, j
            tasks.append((phi[i], gamma[best],
                          X_norm[phi[i]], X_anom[gamma[best]]))
            used.add(best)
        return tasks`,
      libraries: ["numpy", "scikit-learn"],
    },
  },
  {
    id: "memory",
    label: "07 — Strategic Sampling & Forgetting",
    color: "#7c3aed",
    icon: "◫",
    summary: "KL-divergence optimization selects which samples to drop (forget) and which new ones to retain (sample). Keeps memory representative.",
    details: {
      purpose: "Prevent catastrophic forgetting by maintaining a distributional sketch of all seen data. Optimized forgetting removes samples that diverge from new data; sampling selects the most representative new samples.",
      inputs: ["Memory buffer M (l=5000)", "New concept data X_new", "k=1000 (quota)"],
      outputs: ["Updated M_temp with forgotten+sampled data"],
      algorithms: ["KL divergence minimization (feature-wise histograms)", "Weight optimization (scipy minimize)", "Kolmogorov–Smirnov drift detection (α=0.05)"],
      code: `# citadel/cl/memory_manager.py
import numpy as np
from scipy.optimize import minimize
from scipy.stats import ks_2samp

def kl_divergence_binned(p_hist, q_hist):
    eps = 1e-8
    p = np.array(p_hist, dtype=float) + eps
    q = np.array(q_hist, dtype=float) + eps
    p /= p.sum(); q /= q.sum()
    return float(np.sum(p * np.log(p / q)))

class MemoryManager:
    def __init__(self, capacity=5000, quota=1000, n_bins=20):
        self.capacity = capacity
        self.quota = quota
        self.n_bins = n_bins
        self.buffer: np.ndarray = None

    def detect_drift(self, X_new, alpha=0.05):
        if self.buffer is None: return True, 0.0
        stats = [ks_2samp(self.buffer[:, j], X_new[:, j]).statistic
                 for j in range(X_new.shape[1])]
        severity = float(np.mean(stats))
        pvals = [ks_2samp(self.buffer[:, j], X_new[:, j]).pvalue
                 for j in range(X_new.shape[1])]
        return any(p < alpha for p in pvals), severity

    def _weighted_hist(self, X, weights, bins):
        hists = []
        for j in range(X.shape[1]):
            h, _ = np.histogram(X[:, j], bins=bins,
                                weights=weights, density=False)
            hists.append(h)
        return hists

    def strategic_forget(self, M_temp, X_new):
        n = len(M_temp)
        def objective(w):
            new_hist = self._weighted_hist(
                X_new, np.ones(len(X_new)) / len(X_new), self.n_bins)
            mem_hist = self._weighted_hist(M_temp, w, self.n_bins)
            return sum(kl_divergence_binned(nh, mh)
                       for nh, mh in zip(new_hist, mem_hist))
        w0 = np.ones(n) / n
        bounds = [(0.5, 1.0)] * n
        res = minimize(objective, w0, bounds=bounds, method="L-BFGS-B")
        w_opt = res.x
        drop_idx = np.where(w_opt < 0.5)[0]
        if len(drop_idx) < self.quota:
            extra = np.argsort(w_opt)[:self.quota - len(drop_idx)]
            drop_idx = np.union1d(drop_idx, extra)
        return np.delete(M_temp, drop_idx, axis=0)

    def strategic_sample(self, M_temp, X_new):
        m = len(X_new)
        def objective(w):
            new_hist = self._weighted_hist(X_new, w, self.n_bins)
            mem_hist = self._weighted_hist(
                M_temp, np.ones(len(M_temp)) / len(M_temp), self.n_bins)
            merged = [(mh + nh) / 2
                      for mh, nh in zip(mem_hist, new_hist)]
            new_raw = self._weighted_hist(
                X_new, np.ones(m) / m, self.n_bins)
            return sum(kl_divergence_binned(nr, mg)
                       for nr, mg in zip(new_raw, merged))
        w0 = np.ones(m) / m
        bounds = [(0.0, 1.0)] * m
        res = minimize(objective, w0, bounds=bounds, method="L-BFGS-B")
        top_idx = np.argsort(res.x)[-self.quota:]
        return np.vstack([M_temp, X_new[top_idx]])`,
      libraries: ["numpy", "scipy"],
    },
  },
  {
    id: "hier",
    label: "08 — Hierarchical Memory",
    color: "#059669",
    icon: "▣",
    summary: "Organizes memory into L=10 levels. Drift severity → level assignment. Geometric allocation per level.",
    details: {
      purpose: "Prioritize recent or highly-drifted data by allocating more memory to lower-indexed levels. Ensures M always holds exactly l=5000 representative samples.",
      inputs: ["M_temp after sampling/forgetting", "KS drift severity score s", "λ=5.5, L_max=10, γ=2"],
      outputs: ["Updated hierarchical buffer M with l samples"],
      algorithms: ["Exponential level mapping", "Geometric memory allocation", "K-Means centroid-nearest sample selection"],
      code: `# citadel/cl/hierarchical_memory.py
import numpy as np
from sklearn.cluster import KMeans

class HierarchicalMemory:
    def __init__(self, capacity=5000, L_max=10,
                 lam=5.5, gamma=2.0):
        self.capacity = capacity
        self.L_max = L_max
        self.lam = lam
        self.gamma = gamma
        self.levels: list[np.ndarray] = [None] * L_max

    def assign_level(self, severity: float) -> int:
        L_min = 1
        num = np.exp(self.lam * severity) - 1
        denom = np.exp(self.lam) - 1
        raw = L_min + (self.L_max - L_min) * (num / denom) + 0.5
        return int(np.clip(np.floor(raw), L_min, self.L_max)) - 1  # 0-indexed

    def _level_alloc(self, level_idx: int) -> int:
        total = sum(1 / (self.gamma ** j)
                    for j in range(self.L_max))
        frac = (1 / (self.gamma ** level_idx)) / total
        return max(1, int(self.capacity * frac))

    def update(self, X_new: np.ndarray, severity: float):
        level = self.assign_level(severity)
        alloc = self._level_alloc(level)
        # Select alloc samples closest to k-means centroids
        n_clusters = min(alloc, len(X_new))
        km = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
        km.fit(X_new)
        dists = np.linalg.norm(
            X_new[:, None] - km.cluster_centers_[None], axis=2)
        selected = np.argmin(dists, axis=0)
        self.levels[level] = X_new[np.unique(selected)][:alloc]
        return self

    @property
    def buffer(self) -> np.ndarray:
        parts = [L for L in self.levels if L is not None]
        if not parts: return np.empty((0,))
        return np.vstack(parts)[:self.capacity]`,
      libraries: ["numpy", "scikit-learn"],
    },
  },
  {
    id: "training",
    label: "09 — Training Pipeline",
    color: "#dc2626",
    icon: "▶",
    summary: "Sequential task training loop: per-task MAE fine-tune + LOF refit on evolving memory buffer.",
    details: {
      purpose: "Orchestrate the full CITADEL lifecycle: drift detection → memory update → MAE training → LOF fitting → evaluation on all prior tasks.",
      inputs: ["Task list T (5 tasks)", "Memory manager", "MAE + LOF instances"],
      outputs: ["Result matrix R ∈ R^{c×c} of PR-AUC scores"],
      algorithms: ["Sequential task arrival", "PR-AUC evaluation", "Backward/Forward transfer computation"],
      code: `# citadel/training/pipeline.py
import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score
from citadel.models.mae import train_mae, extract_latent

class CITADELPipeline:
    def __init__(self, mae, detector, memory_mgr,
                 hier_mem, img_mapper, feature_sel,
                 n_tasks=5):
        self.mae = mae          # MaskedAutoencoder (Keras model)
        self.detector = detector
        self.mem_mgr = memory_mgr
        self.hier = hier_mem
        self.img_mapper = img_mapper
        self.feat_sel = feature_sel
        self.c = n_tasks
        self.R = np.zeros((n_tasks, n_tasks))   # Result matrix

    def _extract_latent(self, X_img: np.ndarray) -> np.ndarray:
        # X_img: (N, H, W) uint8 → encoder input (N, H, W, 1) float32
        X = (X_img[..., np.newaxis].astype(np.float32)) / 255.0
        return self.mae.encoder.predict(X, verbose=0)

    def _train_mae(self, X_img: np.ndarray,
                   epochs=20, lr=1e-3):
        # Recompile with fresh Adam to allow lr changes
        self.mae.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr))
        X = (X_img[..., np.newaxis].astype(np.float32)) / 255.0
        ds = (tf.data.Dataset.from_tensor_slices((X,))
              .shuffle(len(X)).batch(64).prefetch(2))
        self.mae.fit(ds, epochs=epochs, verbose=0)

    def run(self, tasks):
        for i, (X_train, y_train, X_tests, y_tests) in enumerate(tasks):
            # 1. Drift detection & memory update
            drifted, severity = self.mem_mgr.detect_drift(X_train)
            if drifted:
                M = self.mem_mgr.buffer
                if M is not None and len(M):
                    M_temp = self.mem_mgr.strategic_forget(M, X_train)
                    M_temp = self.mem_mgr.strategic_sample(M_temp, X_train)
                else:
                    M_temp = X_train
                self.hier.update(M_temp, severity)
                self.mem_mgr.buffer = self.hier.buffer

            # 2. Convert benign buffer → images, fine-tune MAE
            buf = self.mem_mgr.buffer
            X_img = self.img_mapper.transform(buf)
            self._train_mae(X_img)

            # 3. Refit LOF on updated latent benign features
            Z_train = self._extract_latent(X_img)
            self.detector.fit(Z_train)

            # 4. Evaluate on all seen tasks (build result matrix R)
            for j in range(i + 1):
                Xt, yt = X_tests[j], y_tests[j]
                Xt_img = self.img_mapper.transform(Xt)
                Z_test = self._extract_latent(Xt_img)
                scores = -self.detector.clf.score_samples(Z_test)
                self.R[i, j] = average_precision_score(yt, scores)

        return self.R`,
      libraries: ["tensorflow", "scikit-learn", "numpy"],
    },
  },
  {
    id: "eval",
    label: "10 — Evaluation Metrics",
    color: "#0891b2",
    icon: "◉",
    summary: "LL PR-AUC, Backward Transfer (BWT), Forward Transfer (FWT) computed from the result matrix R.",
    details: {
      purpose: "Holistically measure: (1) overall detection capability over time, (2) retention of past task knowledge, (3) generalization to unseen tasks.",
      inputs: ["Result matrix R ∈ R^{c×c}"],
      outputs: ["LL PR-AUC scalar", "BWT scalar (positive = no forgetting)", "FWT scalar (positive = forward transfer)"],
      algorithms: ["Area under precision-recall curve", "BWT = avg(R[i,j] - R[j,j]) for i>j", "FWT = avg(R[i,j]) for j>i"],
      code: `# citadel/evaluation/metrics.py
import numpy as np

class CLMetrics:
    def __init__(self, R: np.ndarray):
        self.R = R
        self.c = R.shape[0]

    def lifelong_pr_auc(self) -> float:
        total, count = 0.0, 0
        for i in range(self.c):
            for j in range(i + 1):
                total += self.R[i, j]
                count += 1
        return total / count if count else 0.0

    def backward_transfer(self) -> float:
        vals, count = [], 0
        for i in range(1, self.c):
            for j in range(i):
                vals.append(self.R[i, j] - self.R[j, j])
                count += 1
        return float(np.mean(vals)) if vals else 0.0

    def forward_transfer(self) -> float:
        vals = []
        for i in range(self.c - 1):
            for j in range(i + 1, self.c):
                vals.append(self.R[i, j])
        return float(np.mean(vals)) if vals else 0.0

    def report(self):
        return {
            "LL_PR_AUC": round(self.lifelong_pr_auc(), 4),
            "BWT":       round(self.backward_transfer(), 4),
            "FWT":       round(self.forward_transfer(), 4),
        }`,
      libraries: ["numpy", "scikit-learn"],
    },
  },
];

const FOLDER_STRUCTURE = `citadel/
├── data/
│   ├── loader.py            # Dataset loading & normalization
│   ├── feature_selector.py  # PCA-based feature ranking
│   └── tabular_to_image.py  # DeepInsight t-SNE mapper
├── models/
│   ├── mae.py               # Masked Autoencoder (encoder + decoder)
│   └── novelty_detector.py  # LOF wrapper with evaluation
├── cl/
│   ├── concept_creator.py   # K-Means concept matching
│   ├── memory_manager.py    # KL-divergence sampling/forgetting
│   └── hierarchical_memory.py  # Level-based memory allocation
├── training/
│   └── pipeline.py          # Full CITADEL training loop
├── evaluation/
│   └── metrics.py           # LL PR-AUC, BWT, FWT
├── config/
│   └── config.yaml          # Hyperparameters
├── experiments/
│   └── run_citadel.py       # Entry point
├── notebooks/
│   └── analysis.ipynb       # Visualization & ablation
├── requirements.txt         # tensorflow>=2.13, scikit-learn, scipy, pandas
└── README.md`;

const CONFIG_YAML = `# config/config.yaml
data:
  datasets:
    - { name: MQTTset,    path: data/raw/mqttset.csv,    label_col: label }
    - { name: WUSTL-IIoT, path: data/raw/wustl.csv,      label_col: Label }
    - { name: X-IIoTID,   path: data/raw/xii.csv,         label_col: Label }
    - { name: UNSW-NB15,  path: data/raw/unsw.csv,        label_col: label }
    - { name: CIC-IDS-17, path: data/raw/cic17.csv,       label_col: Label }
    - { name: CIC-IDS-18, path: data/raw/cic18.csv,       label_col: Label }

feature_selection:
  variance_threshold: 0.95
  top_k: 31

tabular_to_image:
  img_size: 8

mae:
  latent_dim: 64
  mask_ratio: 0.75
  epochs: 20
  lr: 0.001

lof:
  n_neighbors: 20
  contamination: 0.1

continual_learning:
  n_concepts: 5
  memory_capacity: 5000
  quota: 1000
  n_bins: 20
  L_max: 10
  lambda: 5.5
  gamma: 2.0
  drift_alpha: 0.05

hardware:
  mixed_precision: true   # tf.keras.mixed_precision
  gpu_memory_growth: true
  seed: 42`;

const IMPROVEMENTS = [
  {
    title: "Transformer-based MAE (ViT in Keras)",
    desc: "Replace the Conv encoder with a Vision Transformer using tf.keras and einops. Multi-head self-attention over 2×2 patches gives richer representations for larger feature sets.",
  },
  {
    title: "Contrastive Memory Buffer",
    desc: "Add a supervised contrastive loss (via tf.keras custom loss) between memory buffer samples and new data to sharpen the decision boundary in latent space.",
  },
  {
    title: "Adaptive LOF → Deep SVDD (TF)",
    desc: "Replace LOF with a Deep One-Class Classification model (Deep SVDD) built in Keras, jointly optimizing the encoder and hypersphere radius end-to-end.",
  },
  {
    title: "Online Drift Detection",
    desc: "Use ADWIN or Page-Hinkley test for real-time streaming drift detection instead of batch KS-test. Integrate with tf.data streaming pipelines.",
  },
  {
    title: "TF-Serving Deployment",
    desc: "Export the trained Keras encoder as a SavedModel and serve via TensorFlow Serving for real-time edge IoT inference with sub-millisecond latency.",
  },
  {
    title: "Federated CITADEL with TFF",
    desc: "Extend to federated IoT settings using TensorFlow Federated (TFF), where each device maintains its own CITADEL buffer and periodically aggregates model weights.",
  },
];

export default function App() {
  const [active, setActive] = useState("data");
  const [tab, setTab] = useState("details");

  const mod = MODULES.find((m) => m.id === active);

  return (
    <div style={{
      minHeight: "100vh",
      background: "#080c14",
      color: "#e2e8f0",
      fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
      display: "flex",
      flexDirection: "column",
    }}>
      {/* Header */}
      <header style={{
        borderBottom: "1px solid #1e2d45",
        padding: "24px 32px 20px",
        background: "linear-gradient(180deg,#0d1626 0%,#080c14 100%)",
      }}>
        <div style={{ display: "flex", alignItems: "flex-start", gap: 20 }}>
          <div style={{
            width: 48, height: 48, borderRadius: 8,
            background: "linear-gradient(135deg,#00c2ff,#7c3aed)",
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 22, flexShrink: 0,
          }}>🛡</div>
          <div>
            <div style={{ fontSize: 11, letterSpacing: 4, color: "#4a6fa8", textTransform: "uppercase", marginBottom: 4 }}>
              Implementation Architecture
            </div>
            <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: "#f0f6ff", lineHeight: 1.2 }}>
              CITADEL
            </h1>
            <p style={{ margin: "4px 0 0", fontSize: 12, color: "#4a6fa8" }}>
              Continual Anomaly Detection · IoT Intrusion Detection · Self-supervised + Continual Learning
            </p>
          </div>
        </div>

        {/* Pipeline flow */}
        <div style={{
          marginTop: 20,
          display: "flex", alignItems: "center", gap: 0,
          overflowX: "auto", paddingBottom: 4,
        }}>
          {MODULES.map((m, i) => (
            <div key={m.id} style={{ display: "flex", alignItems: "center", flexShrink: 0 }}>
              <button
                onClick={() => { setActive(m.id); setTab("details"); }}
                style={{
                  background: active === m.id
                    ? `${m.color}22`
                    : "transparent",
                  border: `1px solid ${active === m.id ? m.color : "#1e2d45"}`,
                  borderRadius: 6,
                  color: active === m.id ? m.color : "#4a6fa8",
                  padding: "6px 12px",
                  cursor: "pointer",
                  fontSize: 11,
                  letterSpacing: 0.5,
                  transition: "all 0.15s",
                  whiteSpace: "nowrap",
                }}
              >
                {m.icon} {m.label.split("—")[0].trim()}
              </button>
              {i < MODULES.length - 1 && (
                <div style={{ color: "#1e2d45", padding: "0 4px", fontSize: 14 }}>→</div>
              )}
            </div>
          ))}
        </div>
      </header>

      {/* Body */}
      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
        {/* Sidebar */}
        <aside style={{
          width: 240, flexShrink: 0,
          borderRight: "1px solid #1e2d45",
          padding: "16px 0",
          overflowY: "auto",
          background: "#080c14",
        }}>
          {MODULES.map((m) => (
            <button
              key={m.id}
              onClick={() => { setActive(m.id); setTab("details"); }}
              style={{
                display: "block", width: "100%", textAlign: "left",
                background: active === m.id ? `${m.color}14` : "transparent",
                border: "none",
                borderLeft: `3px solid ${active === m.id ? m.color : "transparent"}`,
                padding: "10px 16px",
                cursor: "pointer",
                color: active === m.id ? m.color : "#4a6fa8",
                fontSize: 11,
                transition: "all 0.15s",
              }}
            >
              <div style={{ fontWeight: 700, marginBottom: 2 }}>{m.label}</div>
              <div style={{ fontSize: 10, color: active === m.id ? `${m.color}99` : "#2d4060", lineHeight: 1.4 }}>
                {m.summary.slice(0, 55)}…
              </div>
            </button>
          ))}

          {/* Extra sections */}
          {[
            { id: "folder", label: "📁  Folder Structure" },
            { id: "config", label: "⚙️  Config (YAML)" },
            { id: "improvements", label: "🚀  Improvements" },
          ].map((s) => (
            <button
              key={s.id}
              onClick={() => setActive(s.id)}
              style={{
                display: "block", width: "100%", textAlign: "left",
                background: active === s.id ? "#ffffff0a" : "transparent",
                border: "none",
                borderLeft: `3px solid ${active === s.id ? "#f59e0b" : "transparent"}`,
                padding: "10px 16px",
                cursor: "pointer",
                color: active === s.id ? "#f59e0b" : "#4a6fa8",
                fontSize: 11,
                fontWeight: 700,
                marginTop: s.id === "folder" ? 12 : 0,
              }}
            >
              {s.label}
            </button>
          ))}
        </aside>

        {/* Main content */}
        <main style={{ flex: 1, overflowY: "auto", padding: "24px 32px" }}>
          {mod ? (
            <>
              {/* Module header */}
              <div style={{
                display: "flex", alignItems: "center", gap: 12, marginBottom: 20,
              }}>
                <span style={{
                  fontSize: 28, width: 44, height: 44,
                  display: "flex", alignItems: "center", justifyContent: "center",
                  background: `${mod.color}18`, borderRadius: 8,
                  color: mod.color,
                }}>{mod.icon}</span>
                <div>
                  <h2 style={{ margin: 0, fontSize: 18, color: "#f0f6ff" }}>{mod.label}</h2>
                  <p style={{ margin: "2px 0 0", fontSize: 12, color: "#4a6fa8" }}>{mod.summary}</p>
                </div>
              </div>

              {/* Tabs */}
              <div style={{ display: "flex", gap: 0, marginBottom: 20, borderBottom: "1px solid #1e2d45" }}>
                {["details", "code"].map((t) => (
                  <button
                    key={t}
                    onClick={() => setTab(t)}
                    style={{
                      background: "transparent", border: "none",
                      borderBottom: `2px solid ${tab === t ? mod.color : "transparent"}`,
                      color: tab === t ? mod.color : "#4a6fa8",
                      padding: "8px 20px", cursor: "pointer",
                      fontSize: 12, fontFamily: "inherit", textTransform: "uppercase",
                      letterSpacing: 1,
                    }}
                  >{t}</button>
                ))}
              </div>

              {tab === "details" && (
                <div style={{ display: "grid", gap: 16 }}>
                  {/* Purpose */}
                  <Card title="Purpose" color={mod.color}>
                    <p style={{ margin: 0, lineHeight: 1.7, fontSize: 13 }}>{mod.details.purpose}</p>
                  </Card>

                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
                    <Card title="Inputs" color={mod.color}>
                      <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12, lineHeight: 2 }}>
                        {mod.details.inputs.map((inp, i) => <li key={i} style={{ color: "#94a3b8" }}>{inp}</li>)}
                      </ul>
                    </Card>
                    <Card title="Outputs" color={mod.color}>
                      <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12, lineHeight: 2 }}>
                        {mod.details.outputs.map((o, i) => <li key={i} style={{ color: "#94a3b8" }}>{o}</li>)}
                      </ul>
                    </Card>
                  </div>

                  <Card title="Algorithms / Methods" color={mod.color}>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                      {mod.details.algorithms.map((a, i) => (
                        <span key={i} style={{
                          background: `${mod.color}18`, border: `1px solid ${mod.color}44`,
                          color: mod.color, padding: "3px 10px", borderRadius: 4, fontSize: 11,
                        }}>{a}</span>
                      ))}
                    </div>
                  </Card>

                  <Card title="Libraries" color={mod.color}>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                      {mod.details.libraries.map((l, i) => (
                        <span key={i} style={{
                          background: "#1e2d45", color: "#7dd3fc",
                          padding: "3px 10px", borderRadius: 4, fontSize: 11,
                        }}>{l}</span>
                      ))}
                    </div>
                  </Card>
                </div>
              )}

              {tab === "code" && (
                <div style={{
                  background: "#0d1626",
                  border: "1px solid #1e2d45",
                  borderRadius: 8,
                  padding: 20,
                  overflowX: "auto",
                }}>
                  <pre style={{
                    margin: 0, fontSize: 11, lineHeight: 1.7,
                    color: "#cbd5e1", whiteSpace: "pre",
                  }}>{mod.details.code}</pre>
                </div>
              )}
            </>
          ) : active === "folder" ? (
            <>
              <h2 style={{ margin: "0 0 20px", color: "#f59e0b", fontSize: 18 }}>📁 Project Folder Structure</h2>
              <div style={{
                background: "#0d1626", border: "1px solid #1e2d45",
                borderRadius: 8, padding: 24,
              }}>
                <pre style={{ margin: 0, fontSize: 12, lineHeight: 1.8, color: "#94a3b8" }}>
                  {FOLDER_STRUCTURE}
                </pre>
              </div>
            </>
          ) : active === "config" ? (
            <>
              <h2 style={{ margin: "0 0 20px", color: "#f59e0b", fontSize: 18 }}>⚙️ Configuration (config.yaml)</h2>
              <div style={{
                background: "#0d1626", border: "1px solid #1e2d45",
                borderRadius: 8, padding: 24,
              }}>
                <pre style={{ margin: 0, fontSize: 12, lineHeight: 1.8, color: "#94a3b8" }}>
                  {CONFIG_YAML}
                </pre>
              </div>
            </>
          ) : active === "improvements" ? (
            <>
              <h2 style={{ margin: "0 0 20px", color: "#f59e0b", fontSize: 18 }}>🚀 Suggested Improvements & Optimizations</h2>
              <div style={{ display: "grid", gap: 14 }}>
                {IMPROVEMENTS.map((imp, i) => (
                  <div key={i} style={{
                    background: "#0d1626", border: "1px solid #1e2d45",
                    borderRadius: 8, padding: 18,
                    borderLeft: "3px solid #f59e0b",
                  }}>
                    <div style={{ fontWeight: 700, color: "#f59e0b", fontSize: 13, marginBottom: 6 }}>
                      {i + 1}. {imp.title}
                    </div>
                    <div style={{ fontSize: 12, color: "#94a3b8", lineHeight: 1.6 }}>{imp.desc}</div>
                  </div>
                ))}
              </div>
            </>
          ) : null}
        </main>
      </div>
    </div>
  );
}

function Card({ title, color, children }) {
  return (
    <div style={{
      background: "#0d1626",
      border: "1px solid #1e2d45",
      borderRadius: 8, padding: 16,
    }}>
      <div style={{
        fontSize: 10, letterSpacing: 2, textTransform: "uppercase",
        color: color, marginBottom: 10, fontWeight: 700,
      }}>{title}</div>
      {children}
    </div>
  );
}
