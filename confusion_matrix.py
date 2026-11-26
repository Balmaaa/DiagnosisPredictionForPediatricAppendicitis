import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pickle
import torch

sys.path.append(str(Path(__file__).parent / "08_GUI Application"))
from backend_predictor import AppendicitisPredictor


class ConfusionMatrixGenerator:
    def __init__(self):
        self.base_path = Path(__file__).parent
        self.backend = None
        self.confusion_data = {}

    def initialize_backend(self) -> None:
        print("Initializing backend predictor for evaluation...")
        try:
            self.backend = AppendicitisPredictor()
            print(f"[OK] Successfully loaded {len(self.backend.models)} models.")
        except Exception as e:
            print(f"[ERROR] Failed to initialize backend predictor: {e}")
            raise

    def load_test_dataset(self) -> tuple:
        pipeline_folder = self.base_path / "03_Preprocessing Pipeline"
        pipeline_files = sorted(pipeline_folder.glob("preprocessing_pipeline_*.pkl"))

        if not pipeline_files:
            raise FileNotFoundError("Preprocessing pipeline artifact not found.")

        with open(pipeline_files[-1], "rb") as f:
            pipeline_data = pickle.load(f)

        for folder in [pipeline_folder, self.base_path]:
            for prefix in ["", "transformer_"]:
                x_path = folder / f"{prefix}X_test.csv"
                y_path = folder / f"{prefix}y_test.csv"
                if x_path.exists() and y_path.exists():
                    X_test = pd.read_csv(x_path)
                    y_test = pd.read_csv(y_path).squeeze()
                    print(f"[OK] Loaded test set from {x_path.name} and {y_path.name} ({len(y_test)} samples).")
                    return X_test, y_test

        if isinstance(pipeline_data, dict):
            for x_key, y_key in [("X_test", "y_test"), ("transformer_X_test", "transformer_y_test")]:
                if x_key in pipeline_data and y_key in pipeline_data:
                    print(f"[OK] Loaded test set from pipeline artifact ({x_key}, {y_key}).")
                    return pipeline_data[x_key], pipeline_data[y_key]

        raise FileNotFoundError("Could not locate X_test and y_test files or keys.")

    def _encode_to_int(self, series: pd.Series) -> np.ndarray:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().all():
            return numeric.fillna(0).astype(np.int64).values

        token_map = {
            "0": 0, "1": 1, "2": 2, "3": 3,
            "no": 0, "false": 0, "negative": 0, "neg": 0, "absent": 0, "normal": 0,
            "yes": 1, "true": 1, "positive": 1, "pos": 1, "present": 1,
            "male": 0, "m": 0, "female": 1, "f": 1,
            "+": 1, "++": 2, "+++": 3,
        }
        cleaned = series.fillna("0").astype(str).str.strip().str.lower()
        mapped = cleaned.map(token_map)
        if mapped.notna().all():
            return mapped.astype(np.int64).values

        codes, _ = pd.factorize(cleaned, sort=True)
        return np.where(mapped.notna(), mapped.fillna(0), codes).astype(np.int64)

    def _prepare_transformer_df(self, X_test: pd.DataFrame, model_obj) -> pd.DataFrame:
        df_tx = X_test.copy()

        ohe_groups = {}
        for col in df_tx.columns:
            if "_" in col:
                prefix, suffix = col.rsplit("_", 1)
                ohe_groups.setdefault(prefix, []).append((col, suffix))

        for base_col, pairs in ohe_groups.items():
            if base_col not in df_tx.columns:
                ohe_cols = [c for c, _ in pairs]
                vals = df_tx[ohe_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
                best_idx = np.argmax(vals, axis=1)
                categories = [s for _, s in pairs]
                df_tx[base_col] = [categories[i] for i in best_idx]

        num_feats = list(getattr(model_obj, "numerical_features", []) or [])
        cat_feats = list(
            getattr(model_obj, "categorical_features", None)
            or getattr(model_obj, "cat_features", None)
            or getattr(self.backend, "categorical_features", None)
            or []
        )
        if isinstance(cat_feats, dict):
            cat_feats = list(cat_feats.keys())

        for col in num_feats:
            if col not in df_tx.columns:
                df_tx[col] = 0.0
            df_tx[col] = pd.to_numeric(df_tx[col], errors="coerce").fillna(0.0).astype(np.float32)

        for col in cat_feats:
            if col not in df_tx.columns:
                df_tx[col] = 0
            df_tx[col] = self._encode_to_int(df_tx[col])

        for col in df_tx.columns:
            if col not in num_feats and (df_tx[col].dtype == object or not np.issubdtype(df_tx[col].dtype, np.number)):
                df_tx[col] = self._encode_to_int(df_tx[col])

        return df_tx

    def _predict_transformer_per_row(self, model_obj, df_tx: pd.DataFrame) -> np.ndarray:
        """Calls model_obj.predict_proba one row at a time for wrappers expecting single-patient rows."""
        row_probs = []
        for i in range(len(df_tx)):
            single_row = df_tx.iloc[[i]]
            out = np.asarray(model_obj.predict_proba(single_row))
            if out.ndim == 0:
                p = float(out)
            elif out.ndim == 1:
                p = float(out[-1])
            else:
                p = float(out[0, -1])
            row_probs.append(p)
        return np.asarray(row_probs, dtype=np.float64)

    def _predict_single_model(self, model_name: str, model_obj, X_test: pd.DataFrame) -> np.ndarray:
        if hasattr(self.backend, "predict_batch"):
            return np.asarray(self.backend.predict_batch(model_name, X_test)).astype(int)

        threshold = getattr(self.backend, "thresholds", {}).get(model_name, 0.5)

        if "transformer" in model_name.lower() and hasattr(model_obj, "predict_proba"):
            df_tx = self._prepare_transformer_df(X_test, model_obj)
            probs = np.asarray(model_obj.predict_proba(df_tx))
            if probs.ndim == 0 or (probs.ndim == 1 and len(probs) != len(df_tx)) or (probs.ndim == 2 and probs.shape[0] != len(df_tx)):
                probs = self._predict_transformer_per_row(model_obj, df_tx)
            elif probs.ndim == 2:
                probs = probs[:, -1]
            return (probs >= threshold).astype(int)

        if isinstance(model_obj, torch.nn.Module):
            model_obj.eval()
            device = next(model_obj.parameters()).device
            with torch.no_grad():
                tensor_x = torch.tensor(X_test.values, dtype=torch.float32, device=device)
                logits = model_obj(tensor_x)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            return (probs >= threshold).astype(int)

        if hasattr(model_obj, "predict_proba"):
            probs = np.asarray(model_obj.predict_proba(X_test))
            if probs.ndim == 2:
                probs = probs[:, 1]
            return (probs >= threshold).astype(int)

        return np.asarray(model_obj.predict(X_test)).astype(int)

    def run_evaluation(self) -> dict:
        self.initialize_backend()
        X_test, y_test = self.load_test_dataset()
        y_true = np.asarray(y_test).astype(int).ravel()

        print("\nEvaluating model performance across test data...")
        self.confusion_data = {}

        for model_name, model_obj in self.backend.models.items():
            estimator = (
                model_obj["model"]
                if isinstance(model_obj, dict) and "model" in model_obj and not hasattr(model_obj, "predict_proba")
                else model_obj
            )
            y_pred = self._predict_single_model(model_name, estimator, X_test)
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            self.confusion_data[model_name] = cm
            print(f"  [OK] {model_name}: TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")

        return self.confusion_data

    def display_and_save(self) -> dict:
        print("\nGenerating confusion matrix visual reports...")
        cm_dict = self.run_evaluation()

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle("Model Performance Confusion Matrices", fontsize=16, fontweight="bold")

        model_names = list(cm_dict.keys())
        for idx, model_name in enumerate(model_names[:4]):
            ax = axes[idx // 2, idx % 2]
            cm = cm_dict[model_name]

            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No Appendicitis", "Appendicitis"],
                yticklabels=["No Appendicitis", "Appendicitis"],
                ax=ax, annot_kws={"size": 14, "weight": "bold"}
            )
            ax.set_title(f"{model_name}", fontsize=12, fontweight="bold")
            ax.set_xlabel("Predicted Label", fontsize=10)
            ax.set_ylabel("True Label", fontsize=10)

        for idx in range(len(model_names), 4):
            axes[idx // 2, idx % 2].set_visible(False)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plot_path = self.base_path / "confusion_matrices_plot.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"[OK] Plot exported successfully to: {plot_path}")
        plt.show()
        plt.close()

        return cm_dict


def main():
    generator = ConfusionMatrixGenerator()
    generator.display_and_save()


if __name__ == "__main__":
    main()