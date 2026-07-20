"""
Feature Scaling Playground (v2)
--------------------------------
Beginner-friendly GUI that makes feature scaling *visible*.
Load a dataset (built-in samples or your own CSV), pick two numeric
columns, apply a scaler, and instantly see the before/after scatter
plots plus per-feature distribution histograms and summary stats.

Stack: Tkinter (GUI) + Matplotlib (plots) + NumPy/Pandas + scikit-learn (scalers)

Run:
    python feature_scaling_playground.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    Normalizer,
)

# ----------------------------------------------------------------------
# Built-in sample datasets (no internet / file needed)
# ----------------------------------------------------------------------

def make_sample_datasets():
    rng = np.random.default_rng(42)

    # 1. Salary vs Age -> classic "different units/scales" example
    age = rng.integers(18, 65, 200).astype(float)
    salary = rng.normal(60000, 20000, 200)
    salary = np.clip(salary, 15000, None)
    df_salary = pd.DataFrame({"Age": age, "Salary": salary})

    # 2. House size vs price -> skewed + large-range example
    size = rng.normal(1800, 700, 200)
    size = np.clip(size, 400, None)
    price = size * rng.normal(150, 30, 200) + rng.normal(0, 20000, 200)
    df_house = pd.DataFrame({"SizeSqFt": size, "Price": price})

    # 3. Height (cm) vs Weight (kg) -> similar-ish scale, gentler example
    height = rng.normal(170, 10, 200)
    weight = rng.normal(70, 15, 200)
    df_body = pd.DataFrame({"HeightCM": height, "WeightKG": weight})

    # 4. Dataset with an outlier feature -> shows RobustScaler value
    normal_vals = rng.normal(50, 5, 195)
    outliers = rng.normal(500, 20, 5)
    feature_with_outliers = np.concatenate([normal_vals, outliers])
    rng.shuffle(feature_with_outliers)
    partner = rng.normal(10, 2, 200)
    df_outliers = pd.DataFrame({"ValueWithOutliers": feature_with_outliers, "Partner": partner})

    return {
        "Age vs Salary": df_salary,
        "House Size vs Price": df_house,
        "Height vs Weight": df_body,
        "Feature with Outliers": df_outliers,
    }


SCALERS = {
    "StandardScaler (z-score)": StandardScaler,
    "MinMaxScaler (0-1)": MinMaxScaler,
    "RobustScaler (median/IQR)": RobustScaler,
    "MaxAbsScaler": MaxAbsScaler,
    "Normalizer (unit norm, per row)": Normalizer,
}


class FeatureScalingPlayground(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Feature Scaling Playground (v2)")
        self.geometry("1150x720")
        self.minsize(950, 620)

        self.datasets = make_sample_datasets()
        self.current_df = None
        self.numeric_cols = []

        self._build_layout()
        self._load_dataset_by_name(list(self.datasets.keys())[0])

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_layout(self):
        # --- Top control bar ---
        controls = ttk.Frame(self, padding=10)
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="Dataset:").grid(row=0, column=0, padx=(0, 4), sticky="w")
        self.dataset_var = tk.StringVar()
        self.dataset_combo = ttk.Combobox(
            controls, textvariable=self.dataset_var,
            values=list(self.datasets.keys()), state="readonly", width=22
        )
        self.dataset_combo.grid(row=0, column=1, padx=(0, 12))
        self.dataset_combo.bind("<<ComboboxSelected>>", lambda e: self._load_dataset_by_name(self.dataset_var.get()))

        ttk.Button(controls, text="Load CSV...", command=self._load_csv).grid(row=0, column=2, padx=(0, 16))

        ttk.Label(controls, text="Feature X:").grid(row=0, column=3, padx=(0, 4))
        self.x_var = tk.StringVar()
        self.x_combo = ttk.Combobox(controls, textvariable=self.x_var, state="readonly", width=16)
        self.x_combo.grid(row=0, column=4, padx=(0, 12))

        ttk.Label(controls, text="Feature Y:").grid(row=0, column=5, padx=(0, 4))
        self.y_var = tk.StringVar()
        self.y_combo = ttk.Combobox(controls, textvariable=self.y_var, state="readonly", width=16)
        self.y_combo.grid(row=0, column=6, padx=(0, 12))

        ttk.Label(controls, text="Scaler:").grid(row=0, column=7, padx=(0, 4))
        self.scaler_var = tk.StringVar(value=list(SCALERS.keys())[0])
        self.scaler_combo = ttk.Combobox(
            controls, textvariable=self.scaler_var,
            values=list(SCALERS.keys()), state="readonly", width=26
        )
        self.scaler_combo.grid(row=0, column=8, padx=(0, 12))

        ttk.Button(controls, text="Apply Scaling", command=self._apply_scaling).grid(row=0, column=9, padx=(0, 6))

        # --- Stats panel ---
        stats_frame = ttk.Frame(self, padding=(10, 0, 10, 10))
        stats_frame.pack(side=tk.TOP, fill=tk.X)

        self.stats_label = ttk.Label(stats_frame, text="", justify="left", font=("Consolas", 10))
        self.stats_label.pack(anchor="w")

        # --- Matplotlib figure ---
        self.fig = Figure(figsize=(11, 6), dpi=100)
        self.ax_scatter_before = self.fig.add_subplot(2, 2, 1)
        self.ax_scatter_after = self.fig.add_subplot(2, 2, 2)
        self.ax_hist_before = self.fig.add_subplot(2, 2, 3)
        self.ax_hist_after = self.fig.add_subplot(2, 2, 4)
        self.fig.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def _load_dataset_by_name(self, name):
        if name not in self.datasets:
            return
        self.dataset_var.set(name)
        self._set_dataframe(self.datasets[name])

    def _load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
        except Exception as e:
            messagebox.showerror("Error loading CSV", str(e))
            return

        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            messagebox.showerror("Not enough numeric columns", "CSV needs at least 2 numeric columns.")
            return

        self.datasets[f"Custom: {path.split('/')[-1]}"] = numeric_df
        self.dataset_combo["values"] = list(self.datasets.keys())
        self._load_dataset_by_name(f"Custom: {path.split('/')[-1]}")

    def _set_dataframe(self, df):
        self.current_df = df.dropna()
        self.numeric_cols = list(self.current_df.select_dtypes(include=[np.number]).columns)

        self.x_combo["values"] = self.numeric_cols
        self.y_combo["values"] = self.numeric_cols
        self.x_var.set(self.numeric_cols[0])
        self.y_var.set(self.numeric_cols[1] if len(self.numeric_cols) > 1 else self.numeric_cols[0])

        self._apply_scaling()

    # ------------------------------------------------------------------
    # Core: scale + plot
    # ------------------------------------------------------------------
    def _apply_scaling(self):
        if self.current_df is None:
            return

        x_col, y_col = self.x_var.get(), self.y_var.get()
        if not x_col or not y_col:
            return

        data = self.current_df[[x_col, y_col]].to_numpy(dtype=float)

        scaler_name = self.scaler_var.get()
        scaler_cls = SCALERS[scaler_name]
        scaler = scaler_cls()
        scaled = scaler.fit_transform(data)

        self._render_plots(data, scaled, x_col, y_col, scaler_name)
        self._render_stats(data, scaled, x_col, y_col, scaler_name)

    def _render_plots(self, before, after, x_col, y_col, scaler_name):
        for ax in (self.ax_scatter_before, self.ax_scatter_after,
                   self.ax_hist_before, self.ax_hist_after):
            ax.clear()

        # Scatter: before
        self.ax_scatter_before.scatter(before[:, 0], before[:, 1], alpha=0.6, color="#3b82f6")
        self.ax_scatter_before.set_title("Before Scaling")
        self.ax_scatter_before.set_xlabel(x_col)
        self.ax_scatter_before.set_ylabel(y_col)

        # Scatter: after
        self.ax_scatter_after.scatter(after[:, 0], after[:, 1], alpha=0.6, color="#ef4444")
        self.ax_scatter_after.set_title(f"After Scaling ({scaler_name.split(' ')[0]})")
        self.ax_scatter_after.set_xlabel(f"{x_col} (scaled)")
        self.ax_scatter_after.set_ylabel(f"{y_col} (scaled)")

        # Histograms: before (both features overlaid)
        self.ax_hist_before.hist(before[:, 0], bins=25, alpha=0.6, label=x_col, color="#3b82f6")
        self.ax_hist_before.hist(before[:, 1], bins=25, alpha=0.6, label=y_col, color="#f59e0b")
        self.ax_hist_before.set_title("Distributions Before")
        self.ax_hist_before.legend(fontsize=8)

        # Histograms: after
        self.ax_hist_after.hist(after[:, 0], bins=25, alpha=0.6, label=f"{x_col} (scaled)", color="#ef4444")
        self.ax_hist_after.hist(after[:, 1], bins=25, alpha=0.6, label=f"{y_col} (scaled)", color="#10b981")
        self.ax_hist_after.set_title("Distributions After")
        self.ax_hist_after.legend(fontsize=8)

        self.fig.tight_layout(pad=3.0)
        self.canvas.draw()

    def _render_stats(self, before, after, x_col, y_col, scaler_name):
        def col_stats(arr):
            return f"mean={arr.mean():8.3f}  std={arr.std():8.3f}  min={arr.min():8.3f}  max={arr.max():8.3f}"

        text = (
            f"Scaler: {scaler_name}\n"
            f"  {x_col:15s} BEFORE  {col_stats(before[:, 0])}\n"
            f"  {y_col:15s} BEFORE  {col_stats(before[:, 1])}\n"
            f"  {x_col:15s} AFTER   {col_stats(after[:, 0])}\n"
            f"  {y_col:15s} AFTER   {col_stats(after[:, 1])}\n"
            "Tip: notice how scale-sensitive algorithms (KNN, SVM, gradient descent, k-means) "
            "would treat the BEFORE data unfairly if one feature's range dwarfs the other."
        )
        self.stats_label.config(text=text)


if __name__ == "__main__":
    app = FeatureScalingPlayground()
    app.mainloop()
