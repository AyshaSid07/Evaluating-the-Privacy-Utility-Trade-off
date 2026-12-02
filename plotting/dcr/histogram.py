import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import glob

record_level_dir = Path("../../results/dcr/record_level")
record_level_files = glob.glob(str(record_level_dir / "*run_1*.csv*"))

output_dir = Path(".")
output_dir.mkdir(parents=True, exist_ok=True)

dfs = []
cols_to_use = ["Dataset", "Configuration", "Run", "DCR"]

for f in record_level_files:
    temp_df = pd.read_csv(f, usecols=lambda c: c in cols_to_use)
    
    if "DCR" in temp_df.columns:
        temp_df["DCR"] = pd.to_numeric(temp_df["DCR"], errors="coerce")
        temp_df = temp_df.dropna(subset=["DCR"])
        
    if "Configuration" in temp_df.columns:
        mask = ~temp_df["Configuration"].str.contains("ARX|Combined|k =", case=False, na=False)
        temp_df = temp_df[mask]
        
    if not temp_df.empty:
        dfs.append(temp_df)

df = pd.concat(dfs, ignore_index=True)

def normalize_dataset_name(name):
    s = str(name).lower()
    if "income" in s: return "ACS Income"
    if "public" in s or "coverage" in s: return "ACS Public Coverage"
    if "employment" in s: return "ACS Employment"
    if "bank" in s: return "Bank Marketing"
    if "credit" in s or "card" in s: return "Credit Card Clients"
    if "meps" in s: return "MEPS"
    return str(name)

df["Dataset_Normalized"] = df["Dataset"].apply(normalize_dataset_name)

dataset_row_labels = {
    "ACS Income": "ACS Income (195,655 Records)",
    "ACS Employment": "ACS Employment (378,818 Records)",
    "ACS Public Coverage": "ACS Public Coverage (138,218 Records)",
    "Bank Marketing": "Bank Marketing (41,188 Records)",
    "Credit Card Clients": "Credit Card Clients (30,000 Records)",
    "MEPS": "MEPS (15,931 Records)",
}

group_1 = ["ACS Income", "ACS Employment"]
group_2 = ["ACS Public Coverage", "Bank Marketing"]
group_3 = ["Credit Card Clients", "MEPS"]

config_name_map = {
    "Baseline": ["Baseline", "No anonymization"],
    "DP ε=10.0": ["epsilon = 10.0", "eps = 10.0", "epsilon = 10", "eps = 10"],
    "DP ε=5.0": ["epsilon = 5.0", "eps = 5.0"],
    "DP ε=3.0": ["epsilon = 3.0", "eps = 3.0"],
    "DP ε=1.0": ["epsilon = 1.0", "eps = 1.0"],
    "DP ε=0.5": ["epsilon = 0.5", "eps = 0.5"],
    "DP ε=0.1": ["epsilon = 0.1", "eps = 0.1"],
}

configs_order = list(config_name_map.keys())

cmap = plt.get_cmap("Set3")
colors = [cmap(i) for i in range(len(configs_order))]
config_colors = dict(zip(configs_order, colors))

def normalize_configuration_name(name):
    name = str(name).lower()
    for label, possible_names in config_name_map.items():
        for possible in possible_names:
            if possible.lower() in name:
                return label
    return None

df["Config_Label"] = df["Configuration"].apply(normalize_configuration_name)
df = df[df["Config_Label"].notna()].copy()

def make_dcr_histogram_grid(dataframe, dataset_group, title, output_path):
    fig, axes = plt.subplots(
        nrows=len(dataset_group),
        ncols=len(configs_order),
        figsize=(22, 7.5), 
        sharey=False
    )

    for row_idx, dataset in enumerate(dataset_group):
        dataset_df = dataframe[dataframe["Dataset_Normalized"] == dataset].copy()

        if dataset_df.empty:
            continue

        x_max = dataset_df["DCR"].quantile(0.99)
        if pd.isna(x_max) or x_max <= 0:
            x_max = dataset_df["DCR"].max()

        x_max = max(x_max * 1.05, 0.10)
        bins = np.linspace(0, x_max, 40)

        for col_idx, config in enumerate(configs_order):
            ax = axes[row_idx, col_idx]

            values = dataset_df[dataset_df["Config_Label"] == config]["DCR"].dropna()
            values = values[values <= x_max]

            if len(values) == 0:
                ax.axis('off') 
                if row_idx == 0:
                    ax.set_title(config, fontsize=13, fontweight="bold", pad=8)
                ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center", va="center", fontsize=16, fontweight="bold", color="gray", alpha=0.5)
                continue

            ax.hist(
                values,
                bins=bins,
                density=True,
                alpha=0.7,
                color=config_colors[config],
                edgecolor="black",
                linewidth=0.4
            )

            if 0.05 <= x_max:
                ax.axvline(0.05, linestyle="--", linewidth=1.2, color="red", alpha=0.7)
            
            ax.grid(axis="y", linestyle="--", alpha=0.4)

            if row_idx == 0:
                ax.set_title(config, fontsize=13, fontweight="bold", pad=8)

            if col_idx == 3:
                ax.text(
                    0.5,
                    1.20 if row_idx == 0 else 1.12,
                    dataset_row_labels.get(dataset, dataset),
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=14,
                    fontweight="bold"
                )

            if col_idx == 0:
                ax.set_ylabel("Density", fontsize=12, fontweight="bold")
            else:
                ax.tick_params(axis='y', which='both', length=0)
                ax.set_yticklabels([])

            if row_idx == len(dataset_group) - 1:
                ax.set_xlabel("DCR", fontsize=12, fontweight="bold")

    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.96)

    plt.subplots_adjust(left=0.03, right=0.99, bottom=0.08, top=0.82, wspace=0.1, hspace=0.5)
    
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

make_dcr_histogram_grid(
    dataframe=df,
    dataset_group=group_1,
    title="Record-Level DCR Distributions: ACS Income & Employment",
    output_path=output_dir / "dcr_histogram_group1.png"
)

make_dcr_histogram_grid(
    dataframe=df,
    dataset_group=group_2,
    title="Record-Level DCR Distributions: ACS Public Coverage & Bank Marketing",
    output_path=output_dir / "dcr_histogram_group2.png"
)

make_dcr_histogram_grid(
    dataframe=df,
    dataset_group=group_3,
    title="Record-Level DCR Distributions: Credit Card Clients & MEPS",
    output_path=output_dir / "dcr_histogram_group3.png"
)