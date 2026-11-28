import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
import re
import glob
import ast

aia_files = glob.glob("../../results/aia/*all_runs*.csv")

output_dir = Path("aia_outputs/plots")
output_dir.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    "ACS Income": ["White", "Black", "American Indian", "Alaska Native", "Native (Mixed)", "Asian", "Hawaiian/Pacific Islander", "Other", "Multi-race"],
    "ACS Employment": ["White", "Black", "American Indian", "Alaska Native", "Native (Mixed)", "Asian", "Hawaiian/Pacific Islander", "Other", "Multi-race"],
    "ACS Public Coverage": ["White", "Black", "American Indian", "Alaska Native", "Native (Mixed)", "Asian", "Hawaiian/Pacific Islander", "Other", "Multi-race"],
    "Bank Marketing": ["No", "Unknown", "Yes"], 
    "Credit Card Clients": ["<50k", "50-100k", "100-200k", ">200k"],
    "MEPS": ["Private", "Public", "Uninsured"]
}

TARGET_NAMES = {
    "ACS Income": "Race",
    "ACS Employment": "Race",
    "ACS Public Coverage": "Race",
    "Bank Marketing": "Housing Loan",
    "Credit Card Clients": "Credit Limit",
    "MEPS": "Insurance"
}

DATASET_SIZES = {
    "ACS Income": "195,655 Records",
    "ACS Public Coverage": "138,218 Records",
    "ACS Employment": "378,818 Records",
    "Bank Marketing": "41,188 Records",
    "Credit Card Clients": "30,000 Records",
    "MEPS": "15,931 Records"
}

target_configs = ["Baseline", "k=15", "Highest l-div.", "t=0.15", "Strongest DP", "Strongest Combined"]
cmap = plt.get_cmap("Set3")

config_colors = {
    "Baseline": cmap(0),
    "k=15": cmap(4),
    "Highest l-div.": cmap(2),
    "t=0.15": cmap(3),
    "Strongest DP": cmap(6),
    "Strongest Combined": cmap(7)
}

l_map = {
    "ACS Income": "l = 5",
    "ACS Employment": "l = 5",
    "ACS Public Coverage": "l = 5",
    "Bank Marketing": "l = 3",
    "Credit Card Clients": "l = 4",
    "MEPS": "l = 3",
}

acs_datasets = ["ACS Income", "ACS Employment", "ACS Public Coverage"]
other_datasets = ["Bank Marketing", "Credit Card Clients", "MEPS"]

acs_legend_map = {
    "Baseline": "Baseline",
    "k=15": "k=15",
    "Highest l-div.": "Highest l-div.",
    "t=0.15": "t=0.15",
    "Strongest DP": "DP ε=0.1",
    "Strongest Combined": "Combined k=5, ε=0.1"
}

others_legend_map = {
    "Baseline": "Baseline",
    "k=15": "k=15",
    "Highest l-div.": "Highest l-div.",
    "t=0.15": "t=0.15",
    "Strongest DP": "DP ε=0.1 / 0.5*",
    "Strongest Combined": "Combined k=5, ε=0.1 / 0.5*"
}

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

def get_plot_config(row):
    ds = row["Dataset_Name"]
    conf = str(row["Configuration"]).lower()
    
    eps_target = "0.1" if ds in ["ACS Income", "ACS Employment", "ACS Public Coverage", "Bank Marketing"] else "0.5"
    
    if "baseline" in conf or "no anonymization" in conf: 
        return "Baseline"
    if "combined" in conf or "layered" in conf:
        if "k = 5" in conf and (f"epsilon = 0.5" in conf or f"eps = 0.5" in conf): 
            return "Strongest Combined"
        return None
    if "dp" in conf:
        if f"epsilon = {eps_target}" in conf or f"eps = {eps_target}" in conf: 
            return "Strongest DP"
        return None
    if "arx" in conf or "k =" in conf:
        target_l = l_map.get(ds, "").lower()
        if target_l and target_l in conf and "k = 5" in conf: 
            return "Highest l-div."
        if "t = 0.15" in conf and "k = 5" in conf: 
            return "t=0.15"
        if "k = 15" in conf and "l =" not in conf and "t =" not in conf: 
            return "k=15"
    return None

all_df["Config_Label"] = all_df.apply(get_plot_config, axis=1)

def safe_eval(val):
    try:
        return ast.literal_eval(val)
    except:
        return []

all_df["Recall_List"] = all_df["BlackBox_Recall_Per_Class"].apply(safe_eval)
plot_df = all_df[all_df["Config_Label"].isin(target_configs)].copy()

def make_recall_plot(dataset_group, title, output_filename, legend_map, footnote=None):
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 8.5)) 
    
    for i, ds in enumerate(dataset_group):
        ax = axes[i]
        ds_df = plot_df[plot_df["Dataset_Name"] == ds]
        
        if ds_df.empty:
            ax.set_title(f"{ds} (Target: {TARGET_NAMES.get(ds, '')})\n(No data)", fontweight="bold")
            ax.axis('off')
            continue

        config_means = {}
        n_classes = 0
        for conf in target_configs:
            conf_df = ds_df[ds_df["Config_Label"] == conf]
            if not conf_df.empty:
                stacked_recalls = np.vstack(conf_df["Recall_List"].values)
                mean_recalls = np.mean(stacked_recalls, axis=0) * 100 
                config_means[conf] = mean_recalls
                n_classes = len(mean_recalls)
        
        if n_classes == 0:
            ax.set_title(f"{ds} (Target: {TARGET_NAMES.get(ds, '')})\n(No valid recall data)", fontweight="bold")
            ax.axis('off')
            continue

        x = np.arange(n_classes)
        n_bars = len(target_configs)
        total_width = 0.85
        bar_width = total_width / n_bars
        start_offset = x - (total_width / 2) + (bar_width / 2)

        for j, conf in enumerate(target_configs):
            if conf in config_means:
                y_vals = config_means[conf]
                bar_x = start_offset + j * bar_width
                
                display_label = legend_map[conf]
                
                ax.bar(bar_x, y_vals, width=bar_width, label=display_label, 
                       color=config_colors[conf], edgecolor="black", alpha=0.85, linewidth=1.0)

        custom_labels = CLASS_NAMES.get(ds, [])
        if len(custom_labels) == n_classes:
            labels = custom_labels
        else:
            labels = [f"Class {k+1}" for k in range(n_classes)]

        ds_size = DATASET_SIZES.get(ds, "")
        ds_target = TARGET_NAMES.get(ds, "")
        ax.set_title(f"{ds} (Target: {ds_target})\n{ds_size}", fontsize=13, fontweight="bold")
        
        ax.set_xticks(x)
        
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=11)
        
        ax.set_ylim(0, 100)
        ax.set_ylabel("Recall (%)", fontweight="bold")
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        ax.set_axisbelow(True)

    plt.tight_layout()
    fig.subplots_adjust(top=0.76, bottom=0.28, wspace=0.15) 

    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.96)

    legend_elements = [Patch(facecolor=config_colors[c], edgecolor="black", label=legend_map[c], alpha=0.85) for c in target_configs]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.90), ncol=6, fontsize=12, frameon=True)

    if footnote:
        fig.text(0.5, 0.02, footnote, ha='center', fontsize=12, style='italic')

    plt.savefig(output_dir / output_filename, dpi=300, bbox_inches="tight")
    plt.close()

make_recall_plot(
    acs_datasets, 
    "Collapse Signature: Per-Class Recall (QI-Only) - ACS Datasets", 
    "aia_collapse_signature_acs.png",
    legend_map=acs_legend_map
)

make_recall_plot(
    other_datasets, 
    "Collapse Signature: Per-Class Recall (QI-Only) - Bank, Credit Card, and MEPS", 
    "aia_collapse_signature_others.png",
    legend_map=others_legend_map,
    footnote="* Bank Marketing uses ε=0.1; Credit Card Clients and MEPS use ε=0.5"
)
