import glob
import re
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

output_dir = Path("./plots")
output_dir.mkdir(parents=True, exist_ok=True)

linkage_files = glob.glob("../../results/linkage/*all_runs*.csv")

def get_dataset_base_name(filename):
    fname = Path(filename).name.lower()
    if "employment" in fname: return "ACS Employment"
    if "income" in fname: return "ACS Income"
    if "bank" in fname: return "Bank Marketing"
    if "credit" in fname: return "Credit Card Clients"
    if "meps" in fname: return "MEPS"
    if "public" in fname: return "ACS Public Coverage"
    return "Unknown Dataset"

files = {get_dataset_base_name(f): f for f in linkage_files}

dataset_l_values = {
    "ACS Income": (3, 5),
    "ACS Public Coverage": (3, 5),
    "ACS Employment": (3, 5),
    "Bank Marketing": (2, 3),
    "Credit Card Clients": (2, 4),
    "MEPS": (2, 3),
}

configs_order = [
    "Baseline",
    "k=3",
    "k=5",
    "k=10",
    "k=15",
    "k=5, low l",
    "k=5, high l",
    "k=5, t=0.15",
    "k=5, t=0.3",
]

acs_legend_labels = {
    "k=5, low l": "k=5, l=3",
    "k=5, high l": "k=5, l=5",
}

other_legend_labels = {
    "k=5, low l": "k=5, low l (2)",
    "k=5, high l": "k=5, high l (3/4)",
}

dataset_display_labels = {
    "ACS Income": "ACS Income\n(195,665 Records)",
    "ACS Public Coverage": "ACS Public Coverage\n(138,218 Records)",
    "ACS Employment": "ACS Employment\n(378,818 Records)",
    "Bank Marketing": "Bank Marketing\n(41,188 Records)",
    "Credit Card Clients": "Credit Card Clients\n(30,000 Records)",
    "MEPS": "MEPS\n(15,931 Records)",
}

acs_datasets = ["ACS Income", "ACS Public Coverage", "ACS Employment"]
other_datasets = ["Bank Marketing", "Credit Card Clients", "MEPS"]

def load_and_standardize(dataset_name, file_path):
    df = pd.read_csv(file_path)
    df["Dataset_Name"] = dataset_name
    target_col = "exact_matches_%" if "exact_matches_%" in df.columns else "Hit_Precision"
    df["Hit_Precision"] = pd.to_numeric(df[target_col], errors="coerce")
    return df

def pattern_regex(pattern):
    escaped = re.escape(pattern)
    if "." in pattern:
        return rf"(?<!\d){escaped}0*(?![\d.])"
    return rf"(?<!\d){escaped}(?![\d.])"

def select_config_rows(df, dataset_name):
    l_low, l_high = dataset_l_values[dataset_name]
    patterns = {
        "Baseline": "No anonymization (Baseline)",
        "k=3": "k = 3",
        "k=5": "k = 5",
        "k=10": "k = 10",
        "k=15": "k = 15",
        "k=5, low l": f"l = {l_low}",
        "k=5, high l": f"l = {l_high}",
        "k=5, t=0.15": "t = 0.15",
        "k=5, t=0.3": "t = 0.3",
    }

    col = "Configuration" if "Configuration" in df.columns else "Dataset"
    cfg_str = df[col].astype(str)
    selected_rows = []

    for label, pattern in patterns.items():
        if label == "Baseline":
            mask = cfg_str.str.contains(pattern, regex=False, na=False)
        else:
            mask = (
                cfg_str.str.contains("ARX", regex=False, na=False)
                & cfg_str.str.contains(pattern_regex(pattern), regex=True, na=False)
            )
            if label in ["k=3", "k=5", "k=10", "k=15"]:
                mask &= (
                    ~cfg_str.str.contains("l =", regex=False, na=False)
                    & ~cfg_str.str.contains("t =", regex=False, na=False)
                )

        match = df[mask].copy()
        if not match.empty:
            match["Config_Label"] = label
            selected_rows.append(match)

    if selected_rows:
        return pd.concat(selected_rows, ignore_index=True)
    return pd.DataFrame()

all_selected = []
for dataset_name, file_path in files.items():
    if dataset_name != "Unknown Dataset":
        df = load_and_standardize(dataset_name, file_path)
        selected = select_config_rows(df, dataset_name)
        all_selected.append(selected)

plot_df = pd.concat(all_selected, ignore_index=True)

cmap = plt.get_cmap("Set3")
colors = [cmap(i) for i in range(len(configs_order))]
config_colors = dict(zip(configs_order, colors))

def make_grouped_boxplot(
    dataframe,
    dataset_group,
    title,
    output_path,
    legend_overrides=None,
    y_max=None,
):
    legend_overrides = legend_overrides or {}
    fig, ax = plt.subplots(figsize=(16, 7))

    box_data = []
    positions = []
    box_colors = []
    xtick_positions = []
    xtick_labels = []

    group_width = 1.6
    n_configs = len(configs_order)
    box_width = group_width / n_configs

    current_pos = 1.0

    for dataset in dataset_group:
        dataset_df = dataframe[dataframe["Dataset_Name"] == dataset]

        for config_idx, config in enumerate(configs_order):
            values = dataset_df[
                dataset_df["Config_Label"] == config
            ]["Hit_Precision"].dropna().values

            if len(values) == 0:
                values = np.array([np.nan])

            pos = current_pos + config_idx * box_width
            box_data.append(values)
            positions.append(pos)
            box_colors.append(config_colors[config])

        center = current_pos + (n_configs - 1) * box_width / 2
        xtick_positions.append(center)
        xtick_labels.append(dataset_display_labels[dataset])

        current_pos += 2.6

    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=box_width * 0.75,
        patch_artist=True,
        showfliers=True,
        medianprops=dict(color="black", linewidth=1.4),
        boxprops=dict(linewidth=1.1),
        whiskerprops=dict(linewidth=1.0),
        capprops=dict(linewidth=1.0),
    )

    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)
        patch.set_edgecolor("black")

    rng = np.random.default_rng(42)
    for pos, values, color in zip(positions, box_data, box_colors):
        clean_values = values[~np.isnan(values)]
        jitter = rng.normal(loc=0, scale=box_width * 0.1, size=len(clean_values))

        ax.scatter(
            np.full(len(clean_values), pos) + jitter,
            clean_values,
            s=22,
            alpha=0.75,
            color=color,
            edgecolor="black",
            linewidth=0.25,
            zorder=3,
            clip_on=False,
        )

    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(xtick_labels, rotation=0, ha="center", fontsize=12)

    ax.set_ylabel("Re-identification success rate (%)", fontsize=14, fontweight="bold")
    ax.set_title(title, pad=52, fontsize=16, fontweight="bold")

    ax.grid(axis="y", linestyle="--", alpha=0.55)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.8)

    if y_max is not None:
        ax.set_ylim(bottom=-1.0, top=y_max)
    else:
        ax.set_ylim(bottom=-1.0)

    legend_handles = [
        Patch(
            facecolor=config_colors[config],
            edgecolor="black",
            alpha=0.75,
            label=legend_overrides.get(config, config),
        )
        for config in configs_order
    ]

    fig.legend(
        handles=legend_handles,
        title="Privacy Configuration",
        loc="upper center",
        ncol=len(configs_order),
        bbox_to_anchor=(0.5, 0.88),
        frameon=True,
        fontsize=11,
        title_fontsize=12,
    )

    plt.subplots_adjust(top=0.78, bottom=0.10, left=0.06, right=0.98)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

make_grouped_boxplot(
    dataframe=plot_df,
    dataset_group=acs_datasets,
    title="Record Linkage Attack Re-identification Success Rate: ACS Datasets",
    output_path=output_dir / "linkage_boxplot_acs_datasets.png",
    legend_overrides=acs_legend_labels,
    y_max=100,
)

make_grouped_boxplot(
    dataframe=plot_df,
    dataset_group=other_datasets,
    title="Record Linkage Attack Re-identification Success Rate: Bank Marketing, Credit Card Clients, and MEPS",
    output_path=output_dir / "linkage_boxplot_bank_card_meps.png",
    legend_overrides=other_legend_labels,
    y_max=100,
)