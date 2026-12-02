# Evaluating the Privacy-Utility Trade-off

This repository contains the experimental framework developed for evaluating privacy-preserving techniques on six public tabular datasets.

The framework includes:
- Traditional anonymization (k-anonymity, l-diversity, t-closeness via ARX)
- Differentially private synthetic data generation (SmartNoise MST)
- Layered combination (ARX followed by DP synthesis)
- Privacy risk assessment (Weighted-match record linkage, black-box Attribute Inference Attack, Distance to Closest Record)
- Downstream ML utility evaluation (TSTR)

---

## Datasets Included

- ACS Employment
- ACS Income
- ACS Public Coverage
- Bank Marketing
- Credit Card Clients
- MEPS

---

## Repository Structure

```text
Evaluating-the-Privacy-Utility-Trade-off/
│
├── Experimental Framework/
│   ├── ACS Employment/
│   ├── ACS Income/
│   ├── ACS Public Coverage/
│   ├── Bank Marketing/
│   ├── Credit Card Clients/
│   └── MEPS/
├── results/
├── plotting/
├── requirements.txt
└── README.md
```

---

## Installation Instructions

### 1. Clone Repository

```bash
git clone [https://github.com/AyshaSid07/Evaluating-the-Privacy-Utility-Trade-off.git](https://github.com/AyshaSid07/Evaluating-the-Privacy-Utility-Trade-off.git)
cd Evaluating-the-Privacy-Utility-Trade-off
```

### 2. Python Requirements

The experiments were run using **Python 3.11.3**. Install the exact package versions listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 3. Java & ARX Requirements

Traditional anonymization was run using **OpenJDK 21.0.11** and **ARX 3.9.2** (`libarx-3.9.2.jar`).

Check your Java installation:

```bash
java -version
javac -version
```

1. Download the **Cross-platform Java Library (Including Dependencies)** for ARX 3.9.2 from [arx.deidentifier.org](https://arx.deidentifier.org/).
2. Extract the archive and place `libarx-3.9.2.jar` (or rename it to `libarx.jar` to match the compile commands below) in the repository root directory.

---

## Running ARX Anonymization

Navigate to a dataset's `anonymization/` folder inside `Experimental Framework/` and compile/run its ARX Java file.

Example for ACS Employment:

```bash
javac -cp "../../../libarx.jar" ARX_employment.java
java -cp ".:../../../libarx.jar" ARX_employment
```

*(On Windows, replace `:` with `;` in the classpath.)*

Replace `ARX_employment` with the corresponding file for the other datasets:
- `ARX_income`
- `ARX_public_coverage`
- `ARX_bank_marketing`
- `ARX_credit_card_clients`
- `ARX_meps`

After anonymization completes, remove fully suppressed records:

```bash
python clean_arx_data.py
```

---

## Experimental Workflow

Each dataset folder under `Experimental Framework/` contains a dataset-specific `README.md` with exact execution commands. The general workflow is:

1. Prepare dataset
2. Split dataset (80% train / 20% test)
3. Add linkage index
4. Apply anonymization using ARX
5. Clean anonymized datasets
6. Generate differentially private synthetic datasets
7. Perform privacy risk assessment (Linkage, AIA, DCR)
8. Evaluate ML utility (TSTR)
9. Generate plots from `plotting/`

---

## Results

The framework generates:
- Record linkage attack results
- Attribute Inference Attack (AIA) results
- Distance to Closest Record (DCR) results
- TSTR utility evaluation results

All final experimental results are stored in the central `results/` directory at the repository root.