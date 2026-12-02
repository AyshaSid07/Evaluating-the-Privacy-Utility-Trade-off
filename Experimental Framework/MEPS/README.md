# MEPS

This folder contains the experimental scripts for evaluating privacy-preserving techniques on the MEPS dataset.

---

## Folder Structure

```text
MEPS/
│
├── anonymization/
│   └── hierarchies/
├── datasets/
├── risk_assessment/
├── utility/
└── README.md
```

---

## Folder Contents

- **`datasets/`** — Dataset preparation and splitting (`fetch_meps.py`, `reverse_one_hot.py`, `split_dataset.py`). Outputs: `MEPS19_RAW.csv`, `MEPS.csv`, `MEPS_train.csv`, `MEPS_test.csv`.
- **`anonymization/`** — k-anonymity, l-diversity, t-closeness, and DP synthesis (`add_index.py`, `ARX_meps.java`, `clean_arx_data.py`, `meps_dp.py`).
- **`risk_assessment/`** — Weighted-match record linkage (`netflix_linkage_attack.py`), Attribute Inference Attack (`attribute_inference_attack.py`), and Distance to Closest Record (`DCR.py`).
- **`utility/`** — TSTR utility evaluation (`utility_meps.py`), reporting balanced accuracy, ROC-AUC, and plain accuracy.

All generated outputs are written to the central `results/` directory at the repository root.

---

## How to Run

Make sure dependencies are installed from the root `requirements.txt` (Python 3.11.3, OpenJDK 21.0.11, ARX 3.9.2):

```bash
pip install -r ../../../requirements.txt
```

### 1. Prepare and Split Dataset (`datasets/`)

> **Prerequisite (AIF360 MEPS data):** `aif360` does not download the raw MEPS file automatically. Before running `fetch_meps.py`, follow the instructions in `<env>/lib/python3.11/site-packages/aif360/data/raw/meps/README.md` to download and convert the 2015 MEPS data (`h181.csv`) and place it in that `aif360/data/raw/meps/` folder.

```bash
python fetch_meps.py
python reverse_one_hot.py
python split_dataset.py
```

### 2. Anonymization & DP Synthesis (`anonymization/`)

```bash
python add_index.py
javac -cp ".:../../../libarx.jar" ARX_meps.java
java -cp ".:../../../libarx.jar" ARX_meps
python clean_arx_data.py
python meps_dp.py
```

### 3. Risk Assessment (`risk_assessment/`)

```bash
python netflix_linkage_attack.py
python attribute_inference_attack.py
python DCR.py
```

### 4. Utility Evaluation (`utility/`)

```bash
python utility_meps.py
```