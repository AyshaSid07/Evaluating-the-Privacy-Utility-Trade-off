# Bank Marketing

This folder contains the experimental scripts for evaluating privacy-preserving techniques on the Bank Marketing dataset.

---

## Folder Structure

```text
Bank Marketing/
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

- **`datasets/`** — Dataset preparation and splitting (`split_dataset.py`), operating on the raw `bank-additional-full.csv` file.
- **`anonymization/`** — $k$-anonymity, $l$-diversity, $t$-closeness, and DP synthesis (`add_index.py`, `ARX_bank_marketing.java`, `clean_arx_data.py`, `bank_marketing_dp.py`), along with attribute generalization hierarchies in `hierarchies/`.
- **`risk_assessment/`** — Weighted-match record linkage (`netflix_linkage_attack.py`), Attribute Inference Attack (`attribute_inference_attack.py`), and Distance to Closest Record (`DCR.py`).
- **`utility/`** — TSTR utility evaluation (`utility_bank_marketing.py`), reporting balanced accuracy, ROC-AUC, and plain accuracy.

All generated outputs are written to the central `results/` directory at the repository root.

---

## How to Run

Make sure dependencies are installed from the root `requirements.txt` (Python 3.11.3, OpenJDK 21.0.11, ARX 3.9.2):

```bash
pip install -r ../../requirements.txt
```

### 1. Prepare and Split Dataset (`datasets/`)

> **Prerequisite (UCI raw data):** Download the **Bank Marketing** dataset (`bank-additional-full.csv`) from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) and place it in `datasets/` before running the split script.

```bash
python split_dataset.py
```

### 2. Anonymization & DP Synthesis (`anonymization/`)

```bash
python add_index.py
javac -cp ".:../../../libarx.jar" ARX_bank_marketing.java
java -cp ".:../../../libarx.jar" ARX_bank_marketing
python clean_arx_data.py
python bank_marketing_dp.py
```

### 3. Risk Assessment (`risk_assessment/`)

```bash
python netflix_linkage_attack.py
python attribute_inference_attack.py
python DCR.py
```

### 4. Utility Evaluation (`utility/`)

```bash
python utility_bank_marketing.py
```