import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pathlib import Path
import re
import glob

aia_files = glob.glob("../../results/aia/*all_runs*.csv")

output_dir = Path("aia_outputs/plots")
output_dir.mkdir(parents=True, exist_ok=True)

dfs = []
for f in aia_files:
    df = pd.read_csv(f)
    fname = Path(f).name.lower()

    if "income" in fname: ds_name = "ACS Income"
    elif "employment" in fname: ds_name = "ACS Employment"
    elif "coverage" in fname or "public" in fname: ds_name = "ACS Public Coverage"
    elif "bank" in fname: ds_name = "Bank Marketing"
    elif "credit" in fname or "card" in fname: ds_name = "Credit Card Clients"
    elif "meps" in fname: ds_name = "MEPS"
    else: ds_name = "Unknown"

    df["Dataset_Name"] = ds_name
    
    if "Dataset" in df.columns and "Configuration" not in df.columns:
        df = df.rename(columns={"Dataset": "Configuration"})
    elif "Dataset & Configuration" in df.columns:
        df = df.rename(columns={"Dataset & Configuration": "Configuration"})

    dfs.append(df)

all_df = pd.concat(dfs, ignore_index=True)

all_df = all_df[all_df["Run"].astype(str).str.lower() != "run"].copy()

all_df = all_df[all_df["Features_Mode"].astype(str).str.upper() == "QI-ONLY"].copy()
all_df = all_df[all_df["Scenario"].astype(str).str.upper() == "A"].copy()

def extract_realization(conf_str):
    m = re.search(r'\(r(\d)\)', str(conf_str))
    return m.group(1) if m else None

all_df["Realization"] = all_df["Configuration"].apply(extract_realization)

all_df["BlackBox_Balanced_Accuracy"] = pd.to_numeric(all_df["BlackBox_Balanced_Accuracy"], errors="coerce")
all_df["BalAcc_Percent"] = all_df["BlackBox_Balanced_Accuracy"] * 100
all_df = all_df.dropna(subset=["BalAcc_Percent"])

l_map = {
    "ACS Income": "l = 5",
    "ACS Employment": "l = 5",
    "ACS Public Coverage": "l = 5",
    "Bank Marketing": "l = 3",
    "Credit Card Clients": "l = 4",
    "MEPS": "l = 3",
}

plot_configs = [
    "Baseline",
    "k=5",
    "l-diversity",
    "t=0.15",
    "DP ε=1.0",
    "k=5 + DP ε=1.0"
]

def get_plot_config(row):
    ds = row["Dataset_Name"]
    conf = str(row["Configuration"]).lower()

    if "baseline" in conf or "no anonymization" in conf:
        return "Baseline"

    if "combined" in conf or "layered" in conf:
        if "k = 5" in conf and ("epsilon = 1.0" in conf or "eps = 1.0" in conf):
            return "k=5 + DP ε=1.0"
        return None

    if "dp" in conf:
        if "epsilon = 1.0" in conf or "eps = 1.0" in conf:
            return "DP ε=1.0"
        return None

    if "arx" in conf or "k =" in conf:
        target_l = l_map.get(ds, "").lower()
        if target_l and target_l in conf and "k = 5" in conf:
            return "l-diversity"
        if "t = 0.15" in conf and "k = 5" in conf:
            return "t=0.15"
        if "k = 5" in conf and "l =" not in conf and "t =" not in conf:
            return "k=5"

    return None

all_df["Config_Label"] = all_df.apply(get_plot_config, axis=1)
plot_df = all_df[all_df["Config_Label"].notna()].copy()

dataset_display_labels = {
    "ACS Income": "ACS Income\n(195,655 Records)",
    "ACS Public Coverage": "ACS Public Coverage\n(138,218 Records)",
    "ACS Employment": "ACS Employment\n(378,818 Records)",
    "Bank Marketing": "Bank Marketing\n(41,188 Records)",
    "Credit Card Clients": "Credit Card Clients\n(30,000 Records)",
    "MEPS": "MEPS\n(15,931 Records)",
}

acs_datasets = ["ACS Income", "ACS Public Coverage", "ACS Employment"]
other_datasets = ["Bank Marketing", "Credit Card Clients", "MEPS"]

cmap = plt.get_cmap("Set3")
colors = [cmap(i) for i in range(len(plot_configs))]
config_colors = dict(zip(plot_configs, colors))

REALIZATION_MARKERS = {None: "o", "1": "o", "2": "^", "3": "s"}
REALIZATION_LABELS = {"1": "Realization 1", "2": "Realization 2", "3": "Realization 3"}

def make_aia_boxplot(dataframe, dataset_group, title, output_path, y_min=0, y_max=100):
    fig, ax = plt.subplots(figsize=(15, 7.6))

    box_data = []
    positions = []
    box_colors = []
    xtick_positions = []
    xtick_labels = []

    group_width = 1.35
    n_configs = len(plot_configs)
    box_width = group_width / n_configs
    current_pos = 1.0

    position_subsets = []

    for ds in dataset_group:
        ds_df = dataframe[dataframe["Dataset_Name"] == ds]

        for config_idx, config in enumerate(plot_configs):
            subset = ds_df[ds_df["Config_Label"] == config]
            values = subset["BalAcc_Percent"].dropna().values
            if len(values) == 0:
                values = np.array([np.nan])

            pos = current_pos + config_idx * box_width
            box_data.append(values)
            positions.append(pos)
            box_colors.append(config_colors[config])
            position_subsets.append(subset)

        center = current_pos + (n_configs - 1) * box_width / 2
        xtick_positions.append(center)
        xtick_labels.append(dataset_display_labels.get(ds, ds))
        current_pos += 2.45

    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=box_width * 0.72,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.4),
        boxprops=dict(linewidth=1.1),
        whiskerprops=dict(linewidth=1.0),
        capprops=dict(linewidth=1.0),
    )

    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor("black")

    rng = np.random.default_rng(42)

    for pos, color, subset in zip(positions, box_colors, position_subsets):
        if subset.empty:
            continue
        for real_val, real_group in subset.groupby(subset["Realization"], dropna=False):
            clean_values = real_group["BalAcc_Percent"].dropna().values
            if len(clean_values) == 0:
                continue
            marker = REALIZATION_MARKERS.get(real_val, "o")
            jitter = rng.normal(loc=0, scale=box_width * 0.08, size=len(clean_values))
            ax.scatter(
                np.full(len(clean_values), pos) + jitter,
                clean_values,
                s=24,
                alpha=0.75,
                color=color,
                edgecolor="black",
                linewidth=0.3,
                marker=marker,
                zorder=3,
                clip_on=False
            )

    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(xtick_labels, rotation=0, ha="center", fontsize=11)
    
    ax.set_ylabel("QI-only Black-Box Balanced Accuracy (%)", fontsize=14, fontweight="bold")
    ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", linestyle="--", alpha=0.55)

    fig.suptitle(title, y=0.92, fontsize=16, fontweight="bold")

    config_legend = [
        Patch(facecolor=config_colors[c], edgecolor="black", alpha=0.75, label=c)
        for c in plot_configs
    ]
    realization_legend = [
        Line2D([0], [0], marker=REALIZATION_MARKERS[r], color="w",
               markerfacecolor="gray", markeredgecolor="black",
               markersize=8, label=REALIZATION_LABELS[r])
        for r in ["1", "2", "3"]
    ]

    first_legend = fig.legend(
        handles=config_legend,
        title="Privacy configuration",
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 0.88),
        frameon=True,
        fontsize=11,
        title_fontsize=12,
    )
    fig.add_artist(first_legend)

    fig.legend(
        handles=realization_legend,
        title="Data generation (DP / Combined only)",
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.80),
        frameon=True,
        fontsize=10,
        title_fontsize=11,
    )

    plt.subplots_adjust(top=0.72, bottom=0.10, left=0.06, right=0.98)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

make_aia_boxplot(
    plot_df,
    acs_datasets,
    "Attribute Inference Attack (QI-only) Black-Box Balanced Accuracy: ACS Datasets",
    output_dir / "aia_balacc_boxplot_acs.png",
    y_min=0,
    y_max=100,
)

make_aia_boxplot(
    plot_df,
    other_datasets,
    "Attribute Inference Attack (QI-only) Black-Box Balanced Accuracy: Bank, Credit Card, and MEPS",
    output_dir / "aia_balacc_boxplot_bank_card_meps.png",
    y_min=0,
    y_max=100,
)