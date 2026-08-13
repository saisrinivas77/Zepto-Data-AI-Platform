"""
Zepto Delivery Analytics EDA (Exploratory Data Analysis) Module.

Generates univariate, bivariate, multivariate visualizations, correlation heatmaps,
and exports publication-quality PNG charts into analytics/reports/.
"""

import logging
from pathlib import Path
from typing import Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Configure clean aesthetic plot style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def generate_eda_visualizations(
    df: pd.DataFrame,
    output_dir: str = "analytics/reports/"
) -> Dict[str, str]:
    """
    Generate and save complete EDA chart suite:
    1. 01_delivery_time_dist.png (Univariate target distribution)
    2. 02_distance_vs_time.png (Bivariate distance vs delivery time scatter)
    3. 03_weather_boxplot.png (Bivariate weather condition box plot)
    4. 04_correlation_heatmap.png (Multivariate feature correlation matrix)
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_charts = {}

    # --- Chart 1: Target Variable Distribution ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["actual_delivery_time_minutes"], kde=True, color="#2b5c8f", bins=30, ax=ax)
    ax.set_title("Zepto Delivery Time Distribution (Minutes)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Actual Delivery Time (Minutes)", fontsize=11)
    ax.set_ylabel("Order Count", fontsize=11)
    
    mean_val = df["actual_delivery_time_minutes"].mean()
    median_val = df["actual_delivery_time_minutes"].median()
    ax.axvline(mean_val, color="#d9534f", linestyle="--", linewidth=1.8, label=f"Mean ({mean_val:.1f}m)")
    ax.axvline(median_val, color="#5cb85c", linestyle="-.", linewidth=1.8, label=f"Median ({median_val:.1f}m)")
    ax.legend(frameon=True, facecolor="white")
    
    chart_1_path = str(out_path / "01_delivery_time_dist.png")
    plt.tight_layout()
    plt.savefig(chart_1_path, dpi=300)
    plt.close()
    generated_charts["target_distribution"] = chart_1_path

    # --- Chart 2: Bivariate - Distance vs Delivery Time ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df, x="order_distance_km", y="actual_delivery_time_minutes",
        hue="time_of_day", style="vehicle_type", palette="viridis", alpha=0.8, ax=ax
    )
    ax.set_title("Order Distance vs Actual Delivery Time", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Order Distance (km)", fontsize=11)
    ax.set_ylabel("Actual Delivery Time (Minutes)", fontsize=11)
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    
    chart_2_path = str(out_path / "02_distance_vs_time.png")
    plt.tight_layout()
    plt.savefig(chart_2_path, dpi=300)
    plt.close()
    generated_charts["distance_vs_time"] = chart_2_path

    # --- Chart 3: Bivariate - Weather Condition Box Plot ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=df, x="weather_condition", y="actual_delivery_time_minutes",
        palette="Set2", ax=ax, showmeans=True,
        meanprops={"marker":"o", "markerfacecolor":"red", "markeredgecolor":"red"}
    )
    ax.set_title("Impact of Weather Condition on Delivery Time", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Weather Condition", fontsize=11)
    ax.set_ylabel("Actual Delivery Time (Minutes)", fontsize=11)
    
    chart_3_path = str(out_path / "03_weather_boxplot.png")
    plt.tight_layout()
    plt.savefig(chart_3_path, dpi=300)
    plt.close()
    generated_charts["weather_boxplot"] = chart_3_path

    # --- Chart 4: Correlation Heatmap ---
    fig, ax = plt.subplots(figsize=(9, 7))
    num_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[num_cols].corr()
    
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.5, ax=ax)
    ax.set_title("Multivariate Feature Correlation Heatmap", fontsize=13, fontweight="bold", pad=12)
    
    chart_4_path = str(out_path / "04_correlation_heatmap.png")
    plt.tight_layout()
    plt.savefig(chart_4_path, dpi=300)
    plt.close()
    generated_charts["correlation_heatmap"] = chart_4_path

    logger.info(f"Generated {len(generated_charts)} EDA charts in {output_dir}")
    return generated_charts


if __name__ == "__main__":
    from analytics.src.data_loader import load_zepto_dataset
    df = load_zepto_dataset()
    charts = generate_eda_visualizations(df)
    print("EDA Charts generated:", charts)
