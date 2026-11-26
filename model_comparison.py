import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

from confusion_matrix import ConfusionMatrixGenerator


class ModelComparison:
    def __init__(self, confusion_data: dict = None):
        self.confusion_data = confusion_data
        self.comparison_df = None

    def load_model_results(self, confusion_data: dict = None):
        if confusion_data is not None:
            self.confusion_data = confusion_data

        if not self.confusion_data:
            generator = ConfusionMatrixGenerator()
            self.confusion_data = generator.run_evaluation()

        comparison_rows = []

        for model_name, cm in self.confusion_data.items():
            cm = np.asarray(cm)
            tn, fp = cm[0, 0], cm[0, 1]
            fn, tp = cm[1, 0], cm[1, 1]

            total = tn + fp + fn + tp
            accuracy = (tp + tn) / total if total > 0 else 0.0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            ppv = precision
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
            f1_score = (
                2 * (precision * sensitivity) / (precision + sensitivity)
                if (precision + sensitivity) > 0
                else 0.0
            )

            comparison_rows.append({
                "Model": model_name,
                "Dataset": "Regensburg Cohort (Dataset 1)",
                "Accuracy": accuracy,
                "Precision": precision,
                "Sensitivity": sensitivity,
                "Specificity": specificity,
                "F1 Score": f1_score,
                "PPV": ppv,
                "NPV": npv,
            })

        self.comparison_df = pd.DataFrame(comparison_rows)
        print("[OK] Model evaluation metrics successfully computed.")

    def print_comparison_table(self):
        if self.comparison_df is None or self.comparison_df.empty:
            self.load_model_results()

        print("\n" + "=" * 100)
        print("MODEL PERFORMANCE COMPARISON (DATASET 1: REGENSBURG COHORT)")
        print("=" * 100)

        print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Sensitivity':<12} {'Specificity':<12} {'F1 Score':<10}")
        print("-" * 80)

        for _, row in self.comparison_df.iterrows():
            print(
                f"{row['Model']:<20} {row['Accuracy']:<10.4f} {row['Precision']:<10.4f} "
                f"{row['Sensitivity']:<12.4f} {row['Specificity']:<12.4f} {row['F1 Score']:<10.4f}"
            )

        best_accuracy = self.comparison_df.loc[self.comparison_df["Accuracy"].idxmax()]
        best_sensitivity = self.comparison_df.loc[self.comparison_df["Sensitivity"].idxmax()]
        best_specificity = self.comparison_df.loc[self.comparison_df["Specificity"].idxmax()]

        print("\nBest Performing Models:")
        print(f"  Accuracy: {best_accuracy['Model']} ({best_accuracy['Accuracy']:.4f})")
        print(f"  Sensitivity: {best_sensitivity['Model']} ({best_sensitivity['Sensitivity']:.4f})")
        print(f"  Specificity: {best_specificity['Model']} ({best_specificity['Specificity']:.4f})")

    def plot_model_comparison(self, save_path=None):
        if self.comparison_df is None or self.comparison_df.empty:
            self.load_model_results()

        fig, axes = plt.subplots(3, 2, figsize=(14, 15))
        fig.suptitle("Model Performance Comparison - Regensburg Cohort", fontsize=16, fontweight="bold")

        metrics = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1 Score"]
        color = "#2E86AB"

        for metric, ax in zip(metrics, axes.flatten()[:5]):
            x_pos = np.arange(len(self.comparison_df))

            bars = ax.bar(
                x_pos,
                self.comparison_df[metric],
                width=0.5,
                color=color,
                alpha=0.8
            )

            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.01,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=10
                )

            ax.set_title(f"{metric} Comparison", fontsize=12, fontweight="bold")
            ax.set_ylabel(metric, fontsize=10)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(self.comparison_df["Model"], rotation=15, ha="right", fontsize=10)
            ax.set_ylim(0, 1.1)
            ax.grid(True, alpha=0.3)

        axes.flatten()[5].set_visible(False)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97], h_pad=2.2)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Comparison plot saved to: {save_path}")
        else:
            plt.show()

        plt.close()

    def generate_summary_report(self, save_path=None):
        if self.comparison_df is None or self.comparison_df.empty:
            self.load_model_results()

        report = []
        report.append("=" * 100)
        report.append("COMPREHENSIVE MODEL COMPARISON REPORT")
        report.append("Pediatric Appendicitis Prediction System (Regensburg Cohort)")
        report.append("=" * 100)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")

        best_overall = self.comparison_df.loc[self.comparison_df["Accuracy"].idxmax()]
        report.append("EXECUTIVE SUMMARY:")
        report.append("-" * 50)
        report.append(f"Best Overall Model: {best_overall['Model']}")
        report.append(f"Best Accuracy: {best_overall['Accuracy']:.4f}")
        report.append("")

        report.append("MODEL METRICS BREAKDOWN:")
        report.append("-" * 50)
        for _, row in self.comparison_df.iterrows():
            report.append(f"{row['Model']}:")
            report.append(f"  Accuracy: {row['Accuracy']:.4f}")
            report.append(f"  Precision: {row['Precision']:.4f}")
            report.append(f"  Sensitivity: {row['Sensitivity']:.4f}")
            report.append(f"  Specificity: {row['Specificity']:.4f}")
            report.append(f"  F1 Score: {row['F1 Score']:.4f}")
            report.append(f"  PPV: {row['PPV']:.4f}")
            report.append(f"  NPV: {row['NPV']:.4f}")
            report.append("")

        report.append("=" * 100)
        report_text = "\n".join(report)

        if save_path:
            with open(save_path, "w") as f:
                f.write(report_text)
            print(f"Summary report saved to: {save_path}")

        return report_text

    def save_comparison_results(self, base_filename="model_comparison"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        csv_file = f"{base_filename}_table_{timestamp}.csv"
        self.comparison_df.to_csv(csv_file, index=False)
        print(f"Comparison table saved to: {csv_file}")

        plot_file = f"{base_filename}_plot_{timestamp}.png"
        self.plot_model_comparison(save_path=plot_file)

        report_file = f"{base_filename}_report_{timestamp}.txt"
        self.generate_summary_report(save_path=report_file)

        return {
            "csv_file": csv_file,
            "plot_file": plot_file,
            "report_file": report_file,
        }


def main():
    print("=" * 60)
    print("MODEL COMPARISON FOR PEDIATRIC APPENDICITIS PREDICTION")
    print("=" * 60)

    try:
        generator = ConfusionMatrixGenerator()
        cm_results = generator.run_evaluation()

        comparison = ModelComparison(confusion_data=cm_results)
        comparison.load_model_results()
        comparison.print_comparison_table()

        saved_files = comparison.save_comparison_results()

        print(f"\n{'=' * 60}")
        print("MODEL COMPARISON COMPLETED")
        print(f"{'=' * 60}")
        for file_type, file_path in saved_files.items():
            print(f"  {file_type}: {file_path}")

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()