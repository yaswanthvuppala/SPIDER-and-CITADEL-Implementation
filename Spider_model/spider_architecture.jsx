import { useState } from "react";

const COLORS = {
  bg: "#0a0e1a",
  surface: "#111827",
  card: "#1a2235",
  border: "#1e3a5f",
  accent: "#00d4ff",
  accent2: "#7c3aed",
  accent3: "#10b981",
  accent4: "#f59e0b",
  accent5: "#ef4444",
  text: "#e2e8f0",
  muted: "#64748b",
  highlight: "#0ea5e9",
};

const tabs = [
  "Overview",
  "Architecture",
  "Modules",
  "Workflow",
  "Code",
  "Folder",
  "Limitations",
];

const moduleData = [
  {
    id: 1,
    name: "Data / Input Processing",
    icon: "📦",
    color: "#00d4ff",
    description:
      "Handles loading, cleaning, normalizing, and splitting NID datasets into labeled/unlabeled portions and task sequences.",
    tech: ["pandas", "scikit-learn", "numpy", "tf.data"],
    details: [
      "Load raw CSV datasets (KDDCUP'99, CICIDS-2017, UNSW-NB15, AnoShift, etc.)",
      "Remove low-variance / identifier columns",
      "Apply min-max or standard normalization per dataset specs",
      "Split: 70% train | 5% val | 25% test",
      "Partition labeled (r%) vs unlabeled (1-r%) train data",
      "Create ordered task sequences (5–19 tasks per dataset) as tf.data.Dataset",
      "Class Imbalance Ratio (CIR) computation per task",
    ],
    inputs: "Raw CSV files",
    outputs: "Task-wise tf.data.Dataset (Dl, Du per task)",
  },
  {
    id: 2,
    name: "Task Formulation",
    icon: "🗂️",
    color: "#7c3aed",
    description:
      "Creates domain-incremental continual learning task sequences with fixed label space (benign=0 / attack=1) but shifting data distributions.",
    tech: ["tf.data.Dataset", "tf.data.experimental.sample_from_datasets"],
    details: [
      "Domain Incremental Learning Setting (DILS): fixed label space across tasks",
      "Each task = non-overlapping subset with local iid assumption",
      "KDDCUP'99, NSL-KDD: 5 tasks each",
      "CICIDS-2017, CICIDS-2018, AnoShift: 10 tasks",
      "UNSW-NB15: 9 tasks; CIFAR-100: 19 tasks",
      "Measure distribution shift via Optimal Transport Dataset Distance (OTDD)",
      "Ensure each task has imbalanced benign >> attack ratio",
    ],
    inputs: "Preprocessed splits",
    outputs: "Ordered task list T = {D1, D2, ..., Dt}",
  },
  {
    id: 3,
    name: "Pseudo-Label Generator",
    icon: "🏷️",
    color: "#10b981",
    description:
      "Uses the previously trained model f^(t-1) to generate soft pseudo-labels for unlabeled data in current task and buffer memory.",
    tech: ["TensorFlow 2.x", "tf.keras.activations.sigmoid"],
    details: [
      "Previous model f^(t-1) acts as label oracle",
      "Forward pass unlabeled batch Bu through f^(t-1)",
      "Apply threshold (0.5) to sigmoid outputs → binary pseudo-labels ŷ",
      "Also generate pseudo-labels for unlabeled buffer Bmu",
      "Pseudo-labeled data treated identically to labeled for loss computation",
      "Entropy-based confidence filtering (optional enhancement)",
    ],
    inputs: "Unlabeled batches Bu, Bmu; model f^(t-1)",
    outputs: "Pseudo-labeled batches B̂u, B̂mu",
  },
  {
    id: 4,
    name: "Gradient Projection Memory (GPM)",
    icon: "🧠",
    color: "#f59e0b",
    description:
      "Stores orthogonal bases of past task representations via SVD. New gradients are projected orthogonal to this memory to prevent catastrophic forgetting.",
    tech: ["TensorFlow 2.x", "tf.linalg.svd", "numpy"],
    details: [
      "After task t, collect layer-wise activations from ns samples per class (2·ns total)",
      "Build representation matrix R^p_t by forward-passing samples through each layer p",
      "Apply SVD: R = UΣV^T → retain top-k singular vectors s.t. ||Rk||²_F ≥ δ·||R||²_F",
      "Remove common bases using Gram-Schmidt orthogonalization",
      "Append unique bases to Mgpm = {M^p : p=1..P}",
      "During training: ∇θ' = ∇θ - M(M^T ∇θ) → orthogonal residual gradient",
      "Threshold δ is a key hyperparameter (controls memory capacity vs. plasticity)",
    ],
    inputs: "Layer activations, previous Mgpm",
    outputs: "Updated Mgpm, projected gradients ∇'f",
  },
  {
    id: 5,
    name: "Buffer Memory (M)",
    icon: "💾",
    color: "#ef4444",
    description:
      "Finite buffer storing ONLY unlabeled samples from the previous task. No labeled data stored — privacy-preserving by design.",
    tech: ["tf.data.Dataset", "numpy random sampling"],
    details: [
      "Fixed-size buffer M stores unlabeled samples D^(t-1)_u (no labels)",
      "After each task: replace entire buffer with random subset of current task's Du",
      "No Memory Reorganization Policy (MRP) needed → saves 4-8% training time",
      "Buffer samples receive pseudo-labels from f^(t-1) at training time",
      "Reduces class imbalance effect via gradient orthogonalization (not replay of labels)",
      "Buffer size bm ≤ batch size b",
    ],
    inputs: "Unlabeled data D^t_u",
    outputs: "Memory buffer M for next task",
  },
  {
    id: 6,
    name: "Model Architecture",
    icon: "🏗️",
    color: "#00d4ff",
    description:
      "Task-specific neural networks. FC networks for NID tabular data; AlexNet backbone for image datasets.",
    tech: ["tf.keras.Sequential", "tf.keras.layers"],
    details: [
      "NID datasets: Multi-layer Fully Connected (Dense) Keras models",
      "NSL-KDD: Dense[100→500→250→50→1]",
      "CICIDS-2017/18: Dense[100→250→50→1]",
      "UNSW-NB15: Dense[100→250→500→150→50→1]",
      "Image datasets (CIFAR-10/100): tf.keras.applications.AlexNet-style + Dense[100→50→1]",
      "Output: Dense(1, activation='sigmoid') for binary classification",
      "Activation: ReLU at all hidden layers via keras.layers.ReLU()",
      "SGD optimizer via tf.keras.optimizers.SGD with nesterov=True, momentum=0.9",
    ],
    inputs: "Feature vectors x ∈ R^d",
    outputs: "P(attack | x) ∈ [0, 1]",
  },
  {
    id: 7,
    name: "Training Pipeline (SPIDER Core)",
    icon: "⚙️",
    color: "#7c3aed",
    description:
      "The main SPIDER training loop integrating all modules: pseudo-labeling, GPM projection, buffer sampling, and loss optimization.",
    tech: ["TensorFlow 2.x", "tf.GradientTape", "tf.keras"],
    details: [
      "Task 1: standard supervised training on Dl only",
      "Tasks t>1: Step 1 → update GPM from previous task activations",
      "Step 2: Sample batch B = Bmu ∪ Bl ∪ Bu (unlabeled buffer + labeled + unlabeled current)",
      "Step 3: Generate pseudo-labels B̂u, B̂mu using f^(t-1)",
      "Step 4: Compute loss inside tf.GradientTape() context",
      "Step 5: tape.gradient(loss, model.trainable_variables) → project ⊥ GPM → ∇'f",
      "Step 6: optimizer.apply_gradients(zip(∇'f, model.trainable_variables))",
      "After task: replace buffer M with random Du samples",
      "Early stopping via tf.keras.callbacks.EarlyStopping(patience=3, min_delta=0.01)",
      "Max 100 epochs per task",
    ],
    inputs: "Task data Dt = {Dl, Du}, buffer M, GPM Mgpm",
    outputs: "Updated model f^t, updated M, updated Mgpm",
  },
  {
    id: 8,
    name: "Evaluation & Metrics",
    icon: "📊",
    color: "#10b981",
    description:
      "Evaluates NIDS performance on test sets after all tasks complete using AUC-based metrics that handle class imbalance.",
    tech: ["scikit-learn", "matplotlib", "seaborn", "tf.keras.Model.predict"],
    details: [
      "ROC-AUC: overall discrimination ability",
      "PR-AUC (B): precision-recall for benign (majority) class",
      "PR-AUC (A): precision-recall for attack (minority) class — primary metric",
      "5 different task orderings (seeds) → report arithmetic mean",
      "Lower bound (ℓ): Naive SSCL without memory",
      "Upper bound (u): Fully supervised baselines (EWC, A-GEM, MIR, CBRS)",
      "Wall-clock training time comparison",
      "OTDD for measuring distribution shift between tasks",
    ],
    inputs: "Model predictions on test sets",
    outputs: "ROC-AUC, PR-AUC(B), PR-AUC(A) per dataset",
  },
  {
    id: 9,
    name: "Visualization & Output",
    icon: "📈",
    color: "#f59e0b",
    description:
      "Generates performance plots, t-SNE embeddings, and comparative tables for analysis and documentation.",
    tech: ["matplotlib", "seaborn", "sklearn.manifold.TSNE"],
    details: [
      "PR-AUC vs. labeled ratio curves (r = 2%, 10%, 20%)",
      "t-SNE of last-layer activations (AlexNet) to visualize class separability",
      "Training time bar charts across methods",
      "Performance comparison tables (color-coded: red=1st, green=2nd, blue=3rd)",
      "OTDD heatmaps between task pairs",
      "Ablation plots: memory effect, ns sensitivity",
    ],
    inputs: "Metrics, model activations",
    outputs: "Figures, tables, reports",
  },
];

const workflowSteps = [
  {
    phase: "INIT",
    color: "#00d4ff",
    steps: [
      "Load dataset config (name, #tasks, batch_size, arch, lr, wd)",
      "Preprocess: normalize, remove identifiers, engineer features",
      "Create task sequences with imbalanced benign/attack splits",
      "Initialize model fθ, buffer M (empty), Mgpm (empty)",
    ],
  },
  {
    phase: "TASK 1",
    color: "#7c3aed",
    steps: [
      "Train on labeled data Dl¹ only (no GPM, no buffer)",
      "Standard cross-entropy + SGD with Nesterov momentum",
      "Early stopping on validation set",
      "Save model as f⁰θ (will serve as pseudo-label generator for task 2)",
      "Fill buffer M with random samples from Du¹ (unlabeled, no labels)",
    ],
  },
  {
    phase: "TASKS 2..T",
    color: "#10b981",
    steps: [
      "Compute activations At-1 from 2ns samples via f^(t-1) → SVD → add to Mgpm",
      "For each batch: sample Bmu from M, Bl from Dl^t, Bu from Du^t",
      "Generate pseudo-labels: B̂u = f^(t-1)(Bu), B̂mu = f^(t-1)(Bmu)",
      "Combine: B = B̂mu ∪ Bl ∪ B̂u → compute loss Lt",
      "Project gradient: ∇'f = ∇f - M(M^T·∇f) for each layer",
      "Update model with projected gradient via backprop",
      "Replace buffer M with random subset of current Du^t",
    ],
  },
  {
    phase: "EVAL",
    color: "#f59e0b",
    steps: [
      "Run final model on test set (all tasks combined)",
      "Compute ROC-AUC, PR-AUC(B), PR-AUC(A)",
      "Repeat with 5 different task orderings",
      "Report mean metrics; compare against baselines",
    ],
  },
];

const codeSnippets = {
  GPM: `import tensorflow as tf
import numpy as np

class GradientProjectionMemory:
    def __init__(self, threshold: float = 0.97):
        self.threshold = threshold   # δ hyperparameter
        self.memory: dict[int, np.ndarray] = {}  # layer_idx → basis matrix

    def update(self, model: tf.keras.Model, dataset: tf.data.Dataset, task_id: int):
        """Build SVD bases from layer activations after task completion."""
        activations = self._collect_activations(model, dataset)

        for layer_idx, R in activations.items():
            # R shape: (hidden_dim, n_samples)
            # TF SVD: R = U @ tf.linalg.diag(S) @ Vh
            S_vals, U, Vh = tf.linalg.svd(R, full_matrices=False)
            S_vals = S_vals.numpy()
            U = U.numpy()

            # Find k: smallest k s.t. sum(S²[:k]) >= δ * sum(S²)
            S_sq = S_vals ** 2
            total = S_sq.sum()
            cumulative = np.cumsum(S_sq)
            k = int(np.searchsorted(cumulative, self.threshold * total)) + 1
            bases = U[:, :k]  # (hidden_dim, k)

            if layer_idx in self.memory:
                # Gram-Schmidt: remove subspace already captured
                M = self.memory[layer_idx]
                proj = M @ (M.T @ bases)
                bases = bases - proj
                # Re-orthogonalize via QR decomposition
                bases, _ = np.linalg.qr(bases)
                self.memory[layer_idx] = np.concatenate([M, bases], axis=1)
            else:
                self.memory[layer_idx] = bases

    def project_gradients(self, gradients: list, model: tf.keras.Model) -> list:
        """Project each variable's gradient orthogonal to stored bases."""
        projected = []
        dense_idx = 0  # index into memory for Dense layers only

        for var, grad in zip(model.trainable_variables, gradients):
            if grad is None:
                projected.append(grad)
                continue
            if "kernel" in var.name and dense_idx in self.memory:
                M = self.memory[dense_idx]          # (d, k)
                g = grad.numpy()
                g_flat = g.reshape(g.shape[0], -1)  # (out, in) → flatten
                # Projection: ∇' = ∇ - M(Mᵀ∇ᵀ)ᵀ  (operate on input dimension)
                proj = M @ (M.T @ g_flat.T)         # (d, out)
                g_proj = (g_flat.T - proj).T        # (out, d)
                projected.append(tf.constant(g_proj.reshape(g.shape), dtype=grad.dtype))
                dense_idx += 1
            else:
                projected.append(grad)
                if "kernel" in var.name:
                    dense_idx += 1

        return projected

    def _collect_activations(self, model: tf.keras.Model,
                              dataset: tf.data.Dataset) -> dict:
        """Build intermediate-output models to extract layer activations."""
        # Identify ReLU layers (Dense layer outputs before activation)
        relu_layers = [l for l in model.layers if "relu" in l.name.lower()
                       or isinstance(l, tf.keras.layers.ReLU)]

        # Build extractor model with all ReLU outputs
        extractor = tf.keras.Model(
            inputs=model.inputs,
            outputs=[l.output for l in relu_layers]
        )

        all_acts = {i: [] for i in range(len(relu_layers))}

        for batch_x, _ in dataset:
            outputs = extractor(batch_x, training=False)
            if not isinstance(outputs, (list, tuple)):
                outputs = [outputs]
            for i, out in enumerate(outputs):
                all_acts[i].append(out.numpy())

        # Stack and transpose: (hidden_dim, n_samples)
        return {
            i: np.concatenate(acts, axis=0).T
            for i, acts in all_acts.items()
        }`,

  SPIDER: `import tensorflow as tf
import numpy as np
import copy

class SPIDERTrainer:
    def __init__(self, model_fn, gpm, learning_rate=1e-3,
                 buffer_size=1000, labeled_ratio=0.20,
                 max_epochs=100, patience=3):
        self.model = model_fn()          # callable that returns tf.keras.Model
        self.gpm = gpm
        self.optimizer = tf.keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=0.9,
            nesterov=True
        )
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        self.buffer_size = buffer_size
        self.labeled_ratio = labeled_ratio
        self.max_epochs = max_epochs
        self.patience = patience
        self.buffer_X: np.ndarray | None = None   # unlabeled only — no labels stored
        self.prev_model: tf.keras.Model | None = None

    def train_task(self, task_id: int,
                   X_labeled: np.ndarray, y_labeled: np.ndarray,
                   X_unlabeled: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray):

        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            self.optimizer.learning_rate, decay_steps=1, decay_rate=0.96
        )
        best_val_loss = np.inf
        patience_counter = 0

        for epoch in range(self.max_epochs):
            dataset = self._make_combined_dataset(
                X_labeled, y_labeled, X_unlabeled, task_id
            )

            for X_batch, y_batch in dataset:
                self._train_step(X_batch, y_batch, task_id)

            # Validation & early stopping
            y_pred_val = self.model(X_val, training=False)
            val_loss = self.loss_fn(y_val, y_pred_val).numpy()

            if val_loss < best_val_loss - 0.01:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"  Early stop at epoch {epoch+1}")
                    break

        # Post-task: update GPM with this task's activations
        if task_id > 0:
            gpm_ds = tf.data.Dataset.from_tensor_slices(
                (X_labeled, y_labeled)
            ).batch(256)
            self.gpm.update(self.model, gpm_ds, task_id)

        # Save snapshot of model for next task's pseudo-labeling (deep copy weights)
        self.prev_model = tf.keras.models.clone_model(self.model)
        self.prev_model.set_weights(self.model.get_weights())

        # Replace buffer with unlabeled samples — NO labels stored (privacy)
        idx = np.random.choice(len(X_unlabeled),
                               min(self.buffer_size, len(X_unlabeled)),
                               replace=False)
        self.buffer_X = X_unlabeled[idx]

    @tf.function
    def _train_step(self, X_batch, y_batch, task_id):
        with tf.GradientTape() as tape:
            y_pred = self.model(X_batch, training=True)
            loss = self.loss_fn(y_batch, y_pred)

        gradients = tape.gradient(loss, self.model.trainable_variables)

        # Core SPIDER step: project gradients ⊥ GPM for tasks > 0
        if task_id > 0:
            gradients = self.gpm.project_gradients(gradients, self.model)

        self.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables)
        )

    def _make_combined_dataset(self, X_l, y_l, X_u, task_id):
        """Combine labeled, pseudo-labeled unlabeled, and pseudo-labeled buffer."""
        datasets = []

        # Labeled data
        ds_labeled = tf.data.Dataset.from_tensor_slices(
            (X_l.astype(np.float32), y_l.astype(np.float32))
        )
        datasets.append(ds_labeled)

        if task_id > 0 and self.prev_model is not None:
            # Pseudo-label current task's unlabeled data with f^(t-1)
            y_u_prob = self.prev_model(X_u, training=False).numpy().squeeze()
            y_u_pseudo = (y_u_prob > 0.5).astype(np.float32)
            ds_unlabeled = tf.data.Dataset.from_tensor_slices(
                (X_u.astype(np.float32), y_u_pseudo)
            )
            datasets.append(ds_unlabeled)

            # Pseudo-label buffer memory (unlabeled only)
            if self.buffer_X is not None:
                y_m_prob = self.prev_model(self.buffer_X, training=False).numpy().squeeze()
                y_m_pseudo = (y_m_prob > 0.5).astype(np.float32)
                ds_buffer = tf.data.Dataset.from_tensor_slices(
                    (self.buffer_X.astype(np.float32), y_m_pseudo)
                )
                datasets.append(ds_buffer)

        # Concatenate all sources and shuffle
        combined = datasets[0]
        for ds in datasets[1:]:
            combined = combined.concatenate(ds)

        return (combined
                .shuffle(buffer_size=10_000)
                .batch(256)
                .prefetch(tf.data.AUTOTUNE))`,

  DataModule: `import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split

class NIDDataModule:
    DATASET_CONFIGS = {
        "KDDCUP99":   {"n_tasks": 5,  "features": 38,  "scaler": "standard"},
        "NSL-KDD":    {"n_tasks": 5,  "features": 38,  "scaler": "standard"},
        "CICIDS2017": {"n_tasks": 10, "features": 70,  "scaler": "minmax"},
        "CICIDS2018": {"n_tasks": 10, "features": 70,  "scaler": "minmax"},
        "UNSW-NB15":  {"n_tasks": 9,  "features": 202, "scaler": "minmax"},
        "AnoShift":   {"n_tasks": 10, "features": 18,  "scaler": "standard"},
    }

    def __init__(self, dataset_name: str, labeled_ratio: float = 0.20,
                 val_ratio: float = 0.05, test_ratio: float = 0.25, seed: int = 42):
        self.config = self.DATASET_CONFIGS[dataset_name]
        self.labeled_ratio = labeled_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def load_and_preprocess(self, csv_path: str):
        df = pd.read_csv(csv_path)
        # Binary encode: 0=benign, 1=attack
        df["binary_label"] = (df["label"] != "BENIGN").astype(np.float32)
        df = df.drop(columns=["label"])
        # Drop zero-variance columns
        df = df.loc[:, df.std() > 0]

        X = df.drop("binary_label", axis=1).values.astype(np.float32)
        y = df["binary_label"].values.astype(np.float32)

        Scaler = StandardScaler if self.config["scaler"] == "standard" else MinMaxScaler
        X = Scaler().fit_transform(X)
        return X, y

    def create_tasks(self, X: np.ndarray, y: np.ndarray) -> list[dict]:
        n_tasks = self.config["n_tasks"]
        rng = np.random.default_rng(self.seed)
        indices = rng.permutation(len(X))
        task_splits = np.array_split(indices, n_tasks)
        tasks = []

        for i, idx in enumerate(task_splits):
            X_t, y_t = X[idx], y[idx]

            X_tr, X_te, y_tr, y_te = train_test_split(
                X_t, y_t, test_size=self.test_ratio,
                random_state=self.seed, stratify=y_t
            )
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_tr, y_tr,
                test_size=self.val_ratio / (1 - self.test_ratio),
                random_state=self.seed, stratify=y_tr
            )
            X_l, X_u, y_l, _ = train_test_split(
                X_tr, y_tr, train_size=self.labeled_ratio,
                random_state=self.seed, stratify=y_tr
            )

            # Build tf.data.Dataset for test evaluation
            test_ds = (tf.data.Dataset
                       .from_tensor_slices((X_te, y_te))
                       .batch(512)
                       .prefetch(tf.data.AUTOTUNE))

            tasks.append({
                "task_id":     i,
                "X_labeled":   X_l,
                "y_labeled":   y_l,
                "X_unlabeled": X_u,
                "X_val":       X_val,
                "y_val":       y_val,
                "test_ds":     test_ds,
                "X_test":      X_te,
                "y_test":      y_te,
                "cir":         float((y_l == 0).sum()) / max(float((y_l == 1).sum()), 1),
            })
        return tasks

def build_fc_model(input_dim: int, hidden_units: list[int]) -> tf.keras.Model:
    """Build a fully-connected binary classifier (NID backbone)."""
    model = tf.keras.Sequential(name="FC_NID")
    model.add(tf.keras.layers.InputLayer(shape=(input_dim,)))
    for units in hidden_units:
        model.add(tf.keras.layers.Dense(units))
        model.add(tf.keras.layers.ReLU())
        model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    return model

def build_alexnet_binary(input_shape=(32, 32, 3)) -> tf.keras.Model:
    """AlexNet-style backbone + binary head for CIFAR datasets."""
    base = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(50, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="AlexNet_Binary")
    base.build((None,) + input_shape)
    return base`,

  Eval: `import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score, average_precision_score

class SPIDEREvaluator:
    def evaluate(self, model: tf.keras.Model, tasks: list) -> dict:
        """Compute ROC-AUC, PR-AUC(A), PR-AUC(B) over all tasks combined."""
        all_y_true, all_y_score = [], []

        for task in tasks:
            for X_batch, y_batch in task["test_ds"]:
                scores = model(X_batch, training=False).numpy().squeeze()
                all_y_true.append(y_batch.numpy())
                all_y_score.append(scores)

        y_true  = np.concatenate(all_y_true)
        y_score = np.concatenate(all_y_score)

        return {
            "ROC-AUC":   roc_auc_score(y_true, y_score),
            "PR-AUC(A)": average_precision_score(y_true, y_score, pos_label=1),
            "PR-AUC(B)": average_precision_score(1 - y_true, 1 - y_score, pos_label=1),
        }

    def run_experiments(self, model_fn, trainer_cls, tasks, n_seeds=5):
        """Run evaluation across n_seeds task orderings and return mean metrics."""
        all_results = []

        for seed in range(n_seeds):
            tf.random.set_seed(seed)
            np.random.seed(seed)

            from spider.gpm import GradientProjectionMemory
            gpm = GradientProjectionMemory(threshold=0.97)
            trainer = trainer_cls(model_fn=model_fn, gpm=gpm)

            for task in tasks:
                trainer.train_task(
                    task_id=task["task_id"],
                    X_labeled=task["X_labeled"],
                    y_labeled=task["y_labeled"],
                    X_unlabeled=task["X_unlabeled"],
                    X_val=task["X_val"],
                    y_val=task["y_val"],
                )

            results = self.evaluate(trainer.model, tasks)
            all_results.append(results)
            print(f"Seed {seed}: {results}")

        # Arithmetic mean across seeds (as per paper)
        return {k: float(np.mean([r[k] for r in all_results]))
                for k in all_results[0]}`,
};

const folderStructure = `spider/
├── README.md
├── requirements.txt              # tensorflow>=2.12, scikit-learn, etc.
├── setup.py
│
├── configs/                      # YAML configs per dataset
│   ├── kddcup99.yaml
│   ├── cicids2017.yaml
│   ├── anoshift.yaml
│   └── cifar10.yaml
│
├── data/
│   ├── raw/                      # Original CSV files
│   ├── processed/                # Normalized numpy arrays (.npy)
│   └── loaders/
│       ├── __init__.py
│       ├── nid_datamodule.py     # NIDDataModule → tf.data.Dataset per task
│       └── image_datamodule.py   # CIFAR/MNIST task builder (tf.keras.datasets)
│
├── models/
│   ├── __init__.py
│   ├── fc_network.py             # build_fc_model() → tf.keras.Sequential
│   └── alexnet_binary.py         # Conv2D AlexNet-style + Dense binary head
│
├── spider/
│   ├── __init__.py
│   ├── gpm.py                    # GradientProjectionMemory (tf.linalg.svd)
│   ├── buffer.py                 # UnlabeledBufferMemory (numpy arrays)
│   ├── pseudo_labeler.py         # prev_model(X, training=False) → ŷ
│   └── trainer.py                # SPIDERTrainer (tf.GradientTape loop)
│
├── baselines/
│   ├── __init__.py
│   ├── ewc.py                    # EWC via Fisher Info (tf.GradientTape)
│   ├── agem.py                   # A-GEM gradient constraint (TF)
│   ├── mir.py                    # Maximal Interfered Retrieval (TF)
│   ├── cbrs.py                   # Class Balanced Reservoir Sampling
│   └── plcil.py                  # PseudoLabel Class Incremental CL (TF)
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                # roc_auc_score, average_precision_score
│   ├── otdd.py                   # Optimal Transport Dataset Distance
│   └── evaluator.py              # SPIDEREvaluator (multi-seed runner)
│
├── visualization/
│   ├── __init__.py
│   ├── plots.py                  # PR-AUC curves, training time bars
│   └── tsne_viz.py               # t-SNE of Keras layer activations
│
├── scripts/
│   ├── train_spider.py           # Main entrypoint (TF mixed precision support)
│   ├── run_baselines.py          # Evaluate all baselines
│   └── ablation_study.py         # Labeled ratio / ns / memory sensitivity
│
└── tests/
    ├── test_gpm.py               # SVD projection unit tests
    ├── test_datamodule.py        # tf.data pipeline tests
    └── test_trainer.py           # End-to-end SPIDER train step tests`;

const limitations = [
  {
    title: "Closed-World Assumption",
    severity: "High",
    color: "#ef4444",
    description:
      "SPIDER cannot detect zero-day attacks (unseen attack classes at test time). CL assumes fixed label space across tasks.",
    improvement:
      "Integrate open-set recognition (e.g., OpenMax, energy-based OOD detection) or anomaly scoring on top of the binary classifier. Combine with unsupervised one-class methods for novelty detection.",
  },
  {
    title: "Labeling Oracle Assumption",
    severity: "High",
    color: "#ef4444",
    description:
      "The paper assumes a fraction r% of data is cleanly labeled. In practice, enterprise-scale annotation is extremely costly and error-prone.",
    improvement:
      "Add active learning module to query most informative samples for annotation. Use self-supervised pre-training (SimCLR, BYOL) on unlabeled data to reduce labeled data requirement below 2%.",
  },
  {
    title: "Stale Pseudo-Labels",
    severity: "Medium",
    color: "#f59e0b",
    description:
      "Pseudo-labels are generated by f^(t-1) which may be outdated after significant distribution shift, introducing label noise.",
    improvement:
      "Implement confidence-weighted pseudo-labeling (discard low-entropy predictions). Use consistency regularization (MixMatch/FixMatch style) with data augmentation for NID tabular data.",
  },
  {
    title: "Buffer Only Previous Task",
    severity: "Medium",
    color: "#f59e0b",
    description:
      "The buffer only retains samples from task t-1. On long sequences with high drift, older task knowledge may degrade despite GPM.",
    improvement:
      "Implement a hybrid strategy: GPM for structural preservation + small curated exemplars from 2-3 tasks back. Use importance-weighted reservoir sampling based on gradient magnitude.",
  },
  {
    title: "Static GPM Threshold δ",
    severity: "Low",
    color: "#10b981",
    description:
      "The SVD threshold δ is fixed per dataset. A poor δ causes either over-constrained gradients (underfitting) or insufficient past-task protection.",
    improvement:
      "Adaptive δ scheduler that decreases δ (allows more bases) when validation performance drops significantly. Use Bayesian optimization to tune δ per task.",
  },
  {
    title: "Evaluation on Synthetic Datasets",
    severity: "Low",
    color: "#10b981",
    description:
      "Most NID benchmarks (CICIDS-2017/18) are synthetically generated with minimal real concept drift (OTDD ≈ 0.05-0.15).",
    improvement:
      "Evaluate on real-world enterprise network captures (e.g., CAIDA, MAWI) with natural drift. Partner with industry for longitudinal data collection over 6-12 months.",
  },
];

export default function SPIDERArchitecture() {
  const [activeTab, setActiveTab] = useState("Overview");
  const [activeModule, setActiveModule] = useState(null);
  const [activeCode, setActiveCode] = useState("GPM");

  return (
    <div style={{ background: COLORS.bg, minHeight: "100vh", fontFamily: "'JetBrains Mono', 'Courier New', monospace", color: COLORS.text }}>
      {/* Header */}
      <div style={{ background: `linear-gradient(135deg, #0a0e1a 0%, #0d1b3e 50%, #0a0e1a 100%)`, borderBottom: `1px solid ${COLORS.border}`, padding: "24px 32px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 8 }}>
          <div style={{ background: `linear-gradient(135deg, ${COLORS.accent}, ${COLORS.accent2})`, borderRadius: 12, padding: "8px 16px", fontSize: 11, fontWeight: 700, letterSpacing: 2, color: "#fff" }}>
            PAPER → IMPLEMENTATION
          </div>
          <div style={{ color: COLORS.muted, fontSize: 12 }}>IIT Hyderabad · NIDS · Continual Learning</div>
        </div>
        <h1 style={{ margin: 0, fontSize: 28, fontWeight: 800, background: `linear-gradient(90deg, ${COLORS.accent}, ${COLORS.accent2}, ${COLORS.accent3})`, WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent", letterSpacing: -1 }}>
          SPIDER: Complete Implementation Architecture
        </h1>
        <p style={{ margin: "8px 0 0", color: COLORS.muted, fontSize: 13 }}>
          Semi-supervised Privacy-preserving Intrusion detection with Drift-aware continual lEaRning &nbsp;·&nbsp;
          <span style={{ color: COLORS.accent3, fontWeight: 700 }}>TensorFlow 2.x Implementation</span>
        </p>
      </div>

      {/* Tab Bar */}
      <div style={{ display: "flex", gap: 4, padding: "12px 32px", background: COLORS.surface, borderBottom: `1px solid ${COLORS.border}`, overflowX: "auto" }}>
        {tabs.map(t => (
          <button key={t} onClick={() => setActiveTab(t)} style={{
            padding: "8px 20px", borderRadius: 8, border: "none", cursor: "pointer", fontSize: 13, fontWeight: 600, whiteSpace: "nowrap", fontFamily: "inherit",
            background: activeTab === t ? `linear-gradient(135deg, ${COLORS.accent}, ${COLORS.accent2})` : COLORS.card,
            color: activeTab === t ? "#fff" : COLORS.muted,
            transition: "all 0.2s",
          }}>{t}</button>
        ))}
      </div>

      <div style={{ padding: "24px 32px", maxWidth: 1200, margin: "0 auto" }}>

        {/* OVERVIEW TAB */}
        {activeTab === "Overview" && (
          <div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16, marginBottom: 24 }}>
              {[
                { label: "Problem", value: "Semi-supervised NID", icon: "🎯", color: COLORS.accent },
                { label: "Setting", value: "Domain Incremental CL", icon: "🔄", color: COLORS.accent2 },
                { label: "Key Innovation", value: "GPM + Unlabeled Buffer", icon: "💡", color: COLORS.accent3 },
                { label: "Labeled Data", value: "≤ 20% required", icon: "🏷️", color: COLORS.accent4 },
                { label: "Speed Gain", value: "2× faster training", icon: "⚡", color: COLORS.accent5 },
                { label: "Datasets", value: "6 NID + 3 Image", icon: "📦", color: COLORS.accent },
              ].map(item => (
                <div key={item.label} style={{ background: COLORS.card, borderRadius: 12, padding: 20, border: `1px solid ${COLORS.border}` }}>
                  <div style={{ fontSize: 24, marginBottom: 8 }}>{item.icon}</div>
                  <div style={{ color: COLORS.muted, fontSize: 11, textTransform: "uppercase", letterSpacing: 1 }}>{item.label}</div>
                  <div style={{ color: item.color, fontSize: 16, fontWeight: 700, marginTop: 4 }}>{item.value}</div>
                </div>
              ))}
            </div>

            <div style={{ background: COLORS.card, borderRadius: 12, padding: 24, border: `1px solid ${COLORS.border}`, marginBottom: 16 }}>
              <h3 style={{ color: COLORS.accent, margin: "0 0 16px", fontSize: 14, textTransform: "uppercase", letterSpacing: 2 }}>Core Problem Statement</h3>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
                <div>
                  <div style={{ color: COLORS.accent5, fontSize: 12, fontWeight: 700, marginBottom: 8 }}>❌ Existing Challenges</div>
                  {["Catastrophic forgetting under distribution shift", "Requires large labeled datasets", "Memory replay stores labeled data → privacy risk", "Class imbalance degrades minority class detection", "Memory Reorganization Policy adds 4-8% overhead"].map(c => (
                    <div key={c} style={{ color: COLORS.muted, fontSize: 12, padding: "4px 0", borderBottom: `1px solid ${COLORS.border}` }}>— {c}</div>
                  ))}
                </div>
                <div>
                  <div style={{ color: COLORS.accent3, fontSize: 12, fontWeight: 700, marginBottom: 8 }}>✅ SPIDER + TF Solutions</div>
                  {["GPM via tf.linalg.svd prevents CF without labeled replay", "Works with only 2–20% labeled data", "Buffer stores only unlabeled samples (privacy-safe)", "Orthogonal gradient projection via tf.GradientTape handles CI", "No MRP needed → 2× training speedup"].map(s => (
                    <div key={s} style={{ color: COLORS.text, fontSize: 12, padding: "4px 0", borderBottom: `1px solid ${COLORS.border}` }}>+ {s}</div>
                  ))}
                </div>
              </div>
            </div>

            <div style={{ background: COLORS.card, borderRadius: 12, padding: 24, border: `1px solid ${COLORS.border}` }}>
              <h3 style={{ color: COLORS.accent, margin: "0 0 16px", fontSize: 14, textTransform: "uppercase", letterSpacing: 2 }}>Technology Stack</h3>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                {["TensorFlow 2.12+", "Keras (tf.keras)", "scikit-learn", "numpy", "pandas", "matplotlib", "seaborn", "tf.linalg.svd", "CUDA / Nvidia GPU", "Python 3.9+"].map(t => (
                  <span key={t} style={{ background: "#0d1b3e", border: `1px solid ${COLORS.border}`, color: COLORS.accent, padding: "4px 12px", borderRadius: 20, fontSize: 12 }}>{t}</span>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ARCHITECTURE TAB */}
        {activeTab === "Architecture" && (
          <div>
            <div style={{ background: COLORS.card, borderRadius: 12, padding: 24, border: `1px solid ${COLORS.border}`, marginBottom: 16 }}>
              <h3 style={{ color: COLORS.accent, margin: "0 0 20px", fontSize: 14, textTransform: "uppercase", letterSpacing: 2 }}>High-Level Architecture Diagram</h3>
              {/* Architecture Diagram */}
              <div style={{ position: "relative", padding: 16 }}>
                {/* Data Flow */}
                {[
                  { label: "Raw Dataset", sub: "CSV / Images", x: 0, color: COLORS.accent },
                  { label: "Data Module", sub: "Normalize • Split • Tasks", x: 1, color: COLORS.accent2 },
                  { label: "Task Sequence", sub: "D¹→D²→...→Dᵗ", x: 2, color: COLORS.accent3 },
                ].map((node, i) => (
                  <div key={i} style={{ display: "inline-block", marginRight: 12 }}>
                    <div style={{ background: "#0d1b3e", border: `2px solid ${node.color}`, borderRadius: 10, padding: "12px 20px", textAlign: "center", minWidth: 140 }}>
                      <div style={{ color: node.color, fontWeight: 700, fontSize: 13 }}>{node.label}</div>
                      <div style={{ color: COLORS.muted, fontSize: 11 }}>{node.sub}</div>
                    </div>
                    {i < 2 && <span style={{ color: COLORS.muted, fontSize: 20, verticalAlign: "middle", margin: "0 4px" }}>→</span>}
                  </div>
                ))}

                <div style={{ margin: "20px 0", display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 12 }}>
                  {[
                    { label: "Pseudo-Label\nGenerator", sub: "prev_model.predict() → ŷ", color: COLORS.accent3 },
                    { label: "Buffer Memory\nM (unlabeled)", sub: "D^t_u → M (no labels)", color: COLORS.accent5 },
                    { label: "Gradient\nProjection Memory", sub: "tf.linalg.svd → Mgpm", color: COLORS.accent4 },
                    { label: "Binary Classifier\nfθ", sub: "tf.keras.Sequential", color: COLORS.accent },
                  ].map((box, i) => (
                    <div key={i} style={{ background: "#0d1b3e", border: `2px solid ${box.color}`, borderRadius: 10, padding: 16, textAlign: "center" }}>
                      <div style={{ color: box.color, fontWeight: 700, fontSize: 12, whiteSpace: "pre-line" }}>{box.label}</div>
                      <div style={{ color: COLORS.muted, fontSize: 10, marginTop: 4 }}>{box.sub}</div>
                    </div>
                  ))}
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                  <div style={{ background: "#0d1b3e", border: `2px solid ${COLORS.accent2}`, borderRadius: 10, padding: "12px 24px", textAlign: "center", flex: 1 }}>
                    <div style={{ color: COLORS.accent2, fontWeight: 700, fontSize: 14 }}>SPIDER Training Loop (TF)</div>
                    <div style={{ color: COLORS.muted, fontSize: 11 }}>B = B̂mu ∪ Bl ∪ B̂u → tf.GradientTape → project ∇ ⊥ Mgpm → optimizer.apply_gradients</div>
                  </div>
                  <span style={{ color: COLORS.muted, fontSize: 20 }}>→</span>
                  <div style={{ background: "#0d1b3e", border: `2px solid ${COLORS.accent3}`, borderRadius: 10, padding: "12px 24px", textAlign: "center", flex: 1 }}>
                    <div style={{ color: COLORS.accent3, fontWeight: 700, fontSize: 14 }}>Evaluation</div>
                    <div style={{ color: COLORS.muted, fontSize: 11 }}>ROC-AUC · PR-AUC(A) · PR-AUC(B)</div>
                  </div>
                </div>
              </div>
            </div>

            <div style={{ background: COLORS.card, borderRadius: 12, padding: 24, border: `1px solid ${COLORS.border}` }}>
              <h3 style={{ color: COLORS.accent, margin: "0 0 16px", fontSize: 14, textTransform: "uppercase", letterSpacing: 2 }}>Module Interaction Map</h3>
              <div style={{ fontSize: 12, color: COLORS.muted }}>
                {[
                  ["NIDDataModule", "→", "SPIDERTrainer", "provides tf.data.Dataset per task (labeled/unlabeled)"],
                  ["PseudoLabelGenerator (prev_model)", "→", "SPIDERTrainer", "prev_model(X, training=False) → ŷ pseudo-labels"],
                  ["UnlabeledBufferMemory", "↔", "SPIDERTrainer", "provides Bmu in; receives Du after task (no labels)"],
                  ["GradientProjectionMemory", "↔", "SPIDERTrainer", "receives activations via Keras extractor; returns projected ∇"],
                  ["SPIDERTrainer", "→", "SPIDEREvaluator", "trained tf.keras.Model after all tasks complete"],
                  ["SPIDEREvaluator", "→", "Visualization", "metrics dict → matplotlib/seaborn plots & tables"],
                ].map(([a, arrow, b, desc], i) => (
                  <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, padding: "8px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                    <span style={{ color: COLORS.accent, fontWeight: 700, minWidth: 220, fontSize: 11 }}>{a}</span>
                    <span style={{ color: COLORS.accent4, fontSize: 16 }}>{arrow}</span>
                    <span style={{ color: COLORS.accent2, fontWeight: 700, minWidth: 180, fontSize: 11 }}>{b}</span>
                    <span style={{ color: COLORS.muted, fontSize: 11 }}>{desc}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* MODULES TAB */}
        {activeTab === "Modules" && (
          <div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 16 }}>
              {moduleData.map(mod => (
                <div key={mod.id} onClick={() => setActiveModule(activeModule === mod.id ? null : mod.id)}
                  style={{ background: COLORS.card, borderRadius: 12, padding: 16, border: `2px solid ${activeModule === mod.id ? mod.color : COLORS.border}`, cursor: "pointer", transition: "all 0.2s" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                    <span style={{ fontSize: 20 }}>{mod.icon}</span>
                    <span style={{ color: mod.color, fontSize: 12, fontWeight: 700 }}>Module {mod.id}</span>
                  </div>
                  <div style={{ color: COLORS.text, fontSize: 13, fontWeight: 600, marginBottom: 4 }}>{mod.name}</div>
                  <div style={{ color: COLORS.muted, fontSize: 11, marginBottom: 8 }}>{mod.description.slice(0, 80)}...</div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {mod.tech.map(t => (
                      <span key={t} style={{ background: "#0d1b3e", border: `1px solid ${mod.color}44`, color: mod.color, padding: "2px 8px", borderRadius: 12, fontSize: 10 }}>{t}</span>
                    ))}
                  </div>
                </div>
              ))}
            </div>

            {activeModule && (() => {
              const mod = moduleData.find(m => m.id === activeModule);
              return (
                <div style={{ background: COLORS.card, borderRadius: 12, padding: 24, border: `2px solid ${mod.color}` }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "start", marginBottom: 16 }}>
                    <div>
                      <div style={{ color: mod.color, fontSize: 11, fontWeight: 700, textTransform: "uppercase", letterSpacing: 2 }}>Module {mod.id} · {mod.icon}</div>
                      <h3 style={{ color: COLORS.text, margin: "4px 0", fontSize: 18 }}>{mod.name}</h3>
                      <p style={{ color: COLORS.muted, margin: 0, fontSize: 13 }}>{mod.description}</p>
                    </div>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: 16 }}>
                    <div>
                      <div style={{ color: mod.color, fontSize: 11, fontWeight: 700, marginBottom: 8 }}>IMPLEMENTATION DETAILS</div>
                      {mod.details.map((d, i) => (
                        <div key={i} style={{ display: "flex", gap: 8, padding: "5px 0", borderBottom: `1px solid ${COLORS.border}` }}>
                          <span style={{ color: mod.color }}>▸</span>
                          <span style={{ color: COLORS.text, fontSize: 12 }}>{d}</span>
                        </div>
                      ))}
                    </div>
                    <div>
                      <div style={{ background: "#0d1b3e", borderRadius: 8, padding: 16 }}>
                        <div style={{ color: COLORS.accent3, fontSize: 11, fontWeight: 700, marginBottom: 8 }}>INPUT</div>
                        <div style={{ color: COLORS.text, fontSize: 12, marginBottom: 16 }}>{mod.inputs}</div>
                        <div style={{ color: COLORS.accent4, fontSize: 11, fontWeight: 700, marginBottom: 8 }}>OUTPUT</div>
                        <div style={{ color: COLORS.text, fontSize: 12, marginBottom: 16 }}>{mod.outputs}</div>
                        <div style={{ color: COLORS.accent2, fontSize: 11, fontWeight: 700, marginBottom: 8 }}>LIBRARIES</div>
                        {mod.tech.map(t => <div key={t} style={{ color: COLORS.muted, fontSize: 11 }}>• {t}</div>)}
                      </div>
                    </div>
                  </div>
                </div>
              );
            })()}
          </div>
        )}

        {/* WORKFLOW TAB */}
        {activeTab === "Workflow" && (
          <div>
            {workflowSteps.map((phase, pi) => (
              <div key={pi} style={{ marginBottom: 16 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 8 }}>
                  <div style={{ background: phase.color, borderRadius: 6, padding: "4px 16px", color: "#000", fontWeight: 800, fontSize: 12 }}>{phase.phase}</div>
                  <div style={{ flex: 1, height: 1, background: COLORS.border }} />
                </div>
                <div style={{ background: COLORS.card, borderRadius: 12, padding: 20, border: `1px solid ${COLORS.border}`, marginLeft: 8 }}>
                  {phase.steps.map((step, si) => (
                    <div key={si} style={{ display: "flex", gap: 12, padding: "8px 0", borderBottom: si < phase.steps.length - 1 ? `1px solid ${COLORS.border}` : "none" }}>
                      <div style={{ background: phase.color, color: "#000", borderRadius: "50%", width: 22, height: 22, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 11, fontWeight: 800, flexShrink: 0 }}>{si + 1}</div>
                      <div style={{ color: COLORS.text, fontSize: 13 }}>{step}</div>
                    </div>
                  ))}
                </div>
              </div>
            ))}

            <div style={{ background: COLORS.card, borderRadius: 12, padding: 20, border: `1px solid ${COLORS.border}`, marginTop: 16 }}>
              <h3 style={{ color: COLORS.accent, margin: "0 0 12px", fontSize: 13, textTransform: "uppercase", letterSpacing: 2 }}>Key Hyperparameters</h3>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8 }}>
                {[
                  ["δ (GPM threshold)", "0.97", "Controls basis richness"],
                  ["r (labeled ratio)", "0.02–0.20", "Fraction of annotated data"],
                  ["ns (GPM samples)", "10²–10⁵", "Samples per class for SVD"],
                  ["Momentum", "0.9", "Nesterov SGD momentum"],
                  ["LR decay γ", "0.96", "Multistep decay per epoch"],
                  ["Early stop patience", "3", "Epochs without improvement"],
                ].map(([name, val, desc]) => (
                  <div key={name} style={{ background: "#0d1b3e", borderRadius: 8, padding: 12 }}>
                    <div style={{ color: COLORS.accent4, fontSize: 11, fontWeight: 700 }}>{name}</div>
                    <div style={{ color: COLORS.accent, fontSize: 16, fontWeight: 800 }}>{val}</div>
                    <div style={{ color: COLORS.muted, fontSize: 10 }}>{desc}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* CODE TAB */}
        {activeTab === "Code" && (
          <div>
            <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
              {Object.keys(codeSnippets).map(k => (
                <button key={k} onClick={() => setActiveCode(k)} style={{
                  padding: "8px 20px", borderRadius: 8, border: "none", cursor: "pointer", fontSize: 12, fontFamily: "inherit",
                  background: activeCode === k ? COLORS.accent : COLORS.card, color: activeCode === k ? "#000" : COLORS.muted, fontWeight: 700,
                }}>
                  {k === "GPM" ? "gpm.py (tf.linalg.svd)" : k === "SPIDER" ? "trainer.py (GradientTape)" : k === "DataModule" ? "nid_datamodule.py (tf.data)" : "evaluator.py (sklearn)"}
                </button>
              ))}
            </div>
            <div style={{ background: "#080d18", borderRadius: 12, padding: 24, border: `1px solid ${COLORS.border}`, overflowX: "auto" }}>
              <pre style={{ margin: 0, fontSize: 11, lineHeight: 1.7, color: COLORS.text, whiteSpace: "pre-wrap", wordBreak: "break-word" }}>
                <code>{codeSnippets[activeCode]}</code>
              </pre>
            </div>
            <div style={{ marginTop: 12, color: COLORS.muted, fontSize: 11 }}>
              💡 All code uses TensorFlow 2.x with tf.GradientTape for custom training loops. Each class is independently testable and composable with standard Keras workflows.
            </div>
          </div>
        )}

        {/* FOLDER TAB */}
        {activeTab === "Folder" && (
          <div>
            <div style={{ background: "#080d18", borderRadius: 12, padding: 24, border: `1px solid ${COLORS.border}` }}>
              <pre style={{ margin: 0, fontSize: 12, lineHeight: 1.9, color: COLORS.text }}>
                <code>{folderStructure}</code>
              </pre>
            </div>
            <div style={{ marginTop: 16, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <div style={{ background: COLORS.card, borderRadius: 12, padding: 16, border: `1px solid ${COLORS.border}` }}>
                <div style={{ color: COLORS.accent3, fontWeight: 700, fontSize: 12, marginBottom: 8 }}>requirements.txt</div>
                {["tensorflow>=2.12.0", "tensorflow-datasets", "scikit-learn>=1.1", "pandas>=1.5", "numpy>=1.23", "matplotlib>=3.6", "seaborn>=0.12", "pot  # for OTDD", "pyyaml", "tqdm"].map(r => (
                  <div key={r} style={{ color: COLORS.muted, fontSize: 11, padding: "2px 0" }}>• {r}</div>
                ))}
              </div>
              <div style={{ background: COLORS.card, borderRadius: 12, padding: 16, border: `1px solid ${COLORS.border}` }}>
                <div style={{ color: COLORS.accent4, fontWeight: 700, fontSize: 12, marginBottom: 8 }}>Quick Start</div>
                <pre style={{ margin: 0, fontSize: 11, color: COLORS.text, lineHeight: 1.8 }}>{`# Install
pip install -r requirements.txt

# Train SPIDER on CICIDS-2017 (TF backend)
python scripts/train_spider.py \\
  --dataset CICIDS2017 \\
  --labeled_ratio 0.20 \\
  --n_seeds 5 \\
  --mixed_precision true

# Run all baselines
python scripts/run_baselines.py \\
  --dataset CICIDS2017

# Ablation study
python scripts/ablation_study.py \\
  --experiment labeled_ratio`}</pre>
              </div>
            </div>
          </div>
        )}

        {/* LIMITATIONS TAB */}
        {activeTab === "Limitations" && (
          <div>
            {limitations.map((lim, i) => (
              <div key={i} style={{ background: COLORS.card, borderRadius: 12, padding: 20, border: `2px solid ${lim.color}22`, marginBottom: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                  <div style={{ color: COLORS.text, fontWeight: 700, fontSize: 14 }}>{lim.title}</div>
                  <span style={{ background: lim.color + "22", color: lim.color, padding: "3px 12px", borderRadius: 20, fontSize: 11, fontWeight: 700 }}>{lim.severity}</span>
                </div>
                <div style={{ color: COLORS.muted, fontSize: 13, marginBottom: 10 }}>{lim.description}</div>
                <div style={{ background: "#0d1b3e", borderRadius: 8, padding: 12, borderLeft: `3px solid ${COLORS.accent3}` }}>
                  <div style={{ color: COLORS.accent3, fontSize: 11, fontWeight: 700, marginBottom: 4 }}>💡 SUGGESTED IMPROVEMENT</div>
                  <div style={{ color: COLORS.text, fontSize: 12 }}>{lim.improvement}</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
