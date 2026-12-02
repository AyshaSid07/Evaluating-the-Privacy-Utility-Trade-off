# Credit Card Clients

This folder contains the experimental scripts for evaluating privacy-preserving techniques on the Default of Credit Card Clients dataset.

---

## Folder Structure

```text
Credit Card Clients/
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

- **`datasets/`** — Dataset preparation and splitting (`bin_limit_bal.py`, `split_datasets.py`).
- **`anonymization/`** — $k$-anonymity, $l$-diversity, $t$-closeness, and DP synthesis (`add_index.py`, `ARX_credit_card_clients.java`, `clean_arx_data.py`, `credit_card_clients_dp.py`), along with attribute generalization hierarchies in `hierarchies/`.
- **`risk_assessment/`** — Weighted-match record linkage (`netflix_linkage_attack.py`), Attribute Inference Attack (`attribute_inference_attack.py`), and Distance to Closest Record (`DCR.py`).
- **`utility/`** — TSTR utility evaluation (`utility_credit_card_clients.py`), reporting balanced accuracy, ROC-AUC, and plain accuracy.

All generated outputs are written to the central `results/` directory at the repository root.

---

## How to Run

Make sure dependencies are installed from the root `requirements.txt` (Python 3.11.3, OpenJDK 21.0.11, ARX 3.9.2):

```bash
pip install -r ../../requirements.txt
```

### 1. Prepare and Split Dataset (`datasets/`)

> **Prerequisite (UCI raw data):** Download the **Default of Credit Card Clients** dataset (`default of credit card clients.xls`) from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) and place it in `datasets/` before running the preparation scripts.

```bash
python bin_limit_bal.py
python split_datasets.py
```

### 2. Anonymization & DP Synthesis (`anonymization/`)

```bash
python add_index.py
javac -cp ".:../../../libarx.jar" ARX_credit_card_clients.java
java -cp ".:../../../libarx.jar" ARX_credit_card_clients
python clean_arx_data.py
python credit_card_clients_dp.py
```

### 3. Risk Assessment (`risk_assessment/`)

```bash
python netflix_linkage_attack.py
python attribute_inference_attack.py
python DCR.py
```

### 4. Utility Evaluation (`utility/`)

```bash
python utility_credit_card_clients.py
```