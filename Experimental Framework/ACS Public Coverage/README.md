# ACS Public Coverage

This folder contains the experimental scripts for evaluating privacy-preserving techniques on the ACS Public Coverage dataset.

---

## Folder Structure

```text
ACS Public Coverage/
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

- **`datasets/`** — Dataset fetching and splitting via `folktables` (`fetch_public_coverage_data.py`, `split_dataset.py`). Outputs: `folktables_public_coverage_RAW.csv`, `folktables_public_coverage_train.csv`, `folktables_public_coverage_test.csv`.
- **`anonymization/`** — $k$-anonymity, $l$-diversity, $t$-closeness, and DP synthesis (`add_index.py`, `ARX_public_coverage.java`, `clean_arx_data.py`, `public_coverage_dp.py`), along with attribute generalization hierarchies in `hierarchies/`.
- **`risk_assessment/`** — Weighted-match record linkage (`netflix_linkage_attack.py`), Attribute Inference Attack (`attribute_inference_attack.py`), and Distance to Closest Record (`DCR.py`).
- **`utility/`** — TSTR utility evaluation (`utility_public_coverage.py`), reporting balanced accuracy, ROC-AUC, and plain accuracy.

All generated outputs are written to the central `results/` directory at the repository root.

---

## How to Run

Make sure dependencies are installed from the root `requirements.txt` (Python 3.11.3, OpenJDK 21.0.11, ARX 3.9.2):

```bash
pip install -r ../../requirements.txt
```

### 1. Prepare and Split Dataset (`datasets/`)

```bash
python fetch_public_coverage_data.py
python split_dataset.py
```

### 2. Anonymization & DP Synthesis (`anonymization/`)

```bash
python add_index.py
javac -cp ".:../../../libarx.jar" ARX_public_coverage.java
java -cp ".:../../../libarx.jar" ARX_public_coverage
python clean_arx_data.py
python public_coverage_dp.py
```

### 3. Risk Assessment (`risk_assessment/`)

```bash
python netflix_linkage_attack.py
python attribute_inference_attack.py
python DCR.py
```

### 4. Utility Evaluation (`utility/`)

```bash
python utility_public_coverage.py
```