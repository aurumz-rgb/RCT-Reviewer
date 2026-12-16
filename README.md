<p align="center">
  <img src="assets/banner_transparent.png" alt="RCT-Reviewer banner" width="650">
</p>

![Python](https://img.shields.io/badge/python-3.12-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![License](https://img.shields.io/badge/license-GPL%20v3.0-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20618338.svg)](https://doi.org/10.5281/zenodo.20618338)
[![Version](https://img.shields.io/badge/version-v4.0-8A2BE2)](https://github.com/aurumz-rgb/RCT-Reviewer/releases/tag/v4.0)
[![Maintained](https://img.shields.io/badge/maintained-yes-success)](https://github.com/aurumz-rgb/RCT-Reviewer/graphs/commit-activity)
[![CI](https://github.com/RCT-Reviewer/RCT-Reviewer-Online/actions/workflows/ci.yml/badge.svg)](https://github.com/RCT-Reviewer/RCT-Reviewer-Online/actions/workflows/ci.yml)
![Open Source Love](https://badges.frapsoft.com/os/v1/open-source.svg?v=103)

# RCT-Reviewer v4.0

**RCT-Reviewer** is a modernized, standalone version of [RobotReviewer](https://github.com/ijmarshall/robotreviewer), designed as a third-party reference tool for Risk of Bias (RoB) assessment. It preserves RobotReviewer’s original machine learning models—trained on **12,808 randomized controlled trials (RCTs)**—while replacing the legacy infrastructure with Python 3.12, Streamlit, PyMuPDF, and a NumPy implementation of the original CNN ensemble.

> **Important: same models, same inherited accuracy.** RCT-Reviewer runs RobotReviewer’s original trained model weights. Published performance figures therefore apply unchanged; where a metric is carried over from the original RobotReviewer studies, it is marked **(same)**.

---

## 🚀 Quick Start

### Use online

Open **[rct-reviewer.streamlit.app](https://rct-reviewer.streamlit.app/)**. No installation is required.

### Run locally — recommended mode (`app2.py`)

`app2.py` downloads the required model files from Hugging Face Hub on first launch. Git LFS is **not** required for this mode.

**Requirements:** Python 3.12, Git, and an internet connection for the initial model download.

```bash
git clone https://github.com/aurumz-rgb/RCT-Reviewer.git
cd RCT-Reviewer

# Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

# Install dependencies and the spaCy language model
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run the recommended app
python -m streamlit run rct_reviewer/app2.py
```

Other local modes (`app.py` with `.joblib` files and `app1.py` with legacy `.pickle` files) are described under **[Installation & Usage](#-installation--usage)**.

---

## ⚛️ Why Use RCT-Reviewer?

RCT-Reviewer is designed as a **Third-Party Tiebreaker Reference** for systematic reviews. Standard guidelines require two independent human reviewers; when they disagree, this tool provides an instant, objective, and data-driven third opinion to resolve ties.

> **About these figures:** The metrics in this section come from the original RobotReviewer studies and are **the same for RCT-Reviewer (same)**, because the underlying trained models are the same. They are inherited results, not new measurements from the validation harness.

* **Near-Human Accuracy:** The models achieve **71.0% accuracy (same)** for Risk of Bias judgments, performing within **<8% of human expert consensus** (78.3%) [1] **(same as original RobotReviewer)**.
* **Highly Precise Extraction:** In a randomized Cochrane user trial, the models demonstrated **87% Precision** and **90% Recall (same)** for identifying the exact text snippets supporting the bias judgment [2] **(same extraction models)**.
* **Validated Acceptance:** Real-world feasibility studies of the same RobotReviewer model show that human reviewers accept its judgments at a rate equal to that of their human peers (Risk Ratio 1.02) [3] **(same model)**.
* **Rigorous Methodology:** Developed by Marshall, Kuiper, and Wallace, the models were trained on **12,808 clinical trial PDFs** using “distant supervision” to ensure high-quality classification without prohibitive manual labeling costs [1,4] **(same original models)**.

---

## ⚙️ Validation Summary (v4.0)

RCT-Reviewer v4.0 has been independently validated against the original RobotReviewer implementation (2022 master snapshot; 2016–17 models) using a dedicated **five-tier validation harness**.

| Area | RCT-Reviewer v4.0 result | Notes |
| :--- | :--- | :--- |
| **RCT screening — full ensemble (SVM+CNN+ptyp)** | **96.8% accuracy**, 98.1% sensitivity, 95.1% specificity, **0.972 F1**, **0.935 κ**, **0.987 ROC AUC** (n = 751) | Restored full ensemble; stored 2016 full ensemble ROC AUC 0.986. |
| **RCT screening — default PDF mode (SVM+CNN, no ptyp)** | **95.2% accuracy**, 0.957 F1, 0.903 κ, 0.982 ROC AUC | Default when MEDLINE publication-type metadata are not supplied. |
| **Risk-of-Bias fidelity** | **100% agreement** — 6,018/6,018 document × domain judgments identical to the original (κ = 1.0) | Same RoB model weights; identical sentence scores and vectorizer matrices on 14/14 probes. |
| **Inherited RoB and extraction metrics** | **~71.0%** RoB accuracy; **~87%** supporting-text precision; **~90%** recall **(same)** | **(same as original RobotReviewer)** — identical models; results inherited from the original studies. |
| **Live full ensemble vs stored 2016 ensemble** | **99.5%** decision agreement (κ 0.989); exact McNemar p = 0.625 | Reproduction/drift check; not statistically significant and **not evidence of superiority**. |
| **PDF robustness** | **1,000/1,000 PDFs parsed**; median 1.57 s/PDF; Pearson r = 0.97 with length | Descriptive throughput/extraction check; not an accuracy validation. |
| **External human validation (Tier E, Tian 2024)** | Concordance **60.7–76.4%** across four RoB domains (κ 0.25/0.21/0.49/0.13; n = 331) | Open-access PMC PDFs vs deposited publisher-PDF labels; gap consistent with PDF source and parser differences. Control on identical PMC text: **100.0%** agreement; cross-source agreement **78.7%**. |

**Benchmark scope caveat (RCT screening):** Clinical Hedges ground truth (`hedges_is_rct=1`) requires a rigorous treatment RCT assessed from full text (original article, treatment purpose, random allocation, ≥80% follow-up, analysis consistent with design), not merely any report of a randomised trial. RCT-Reviewer’s production target is a broader RCT-report screening task, so some benchmark disagreements reflect this scope difference.

**Ablation experiment (comparison only; not the deployed pipeline):** We also tested the original SVM classifier alone against the full ensemble: full ensemble F1 **0.972** vs **0.925** for the SVM-classifier-alone experiment (ΔF1 −0.046, 95% CI −0.064 to −0.030). RCT-Reviewer itself runs the full SVM+CNN(+ptyp) ensemble.

The complete methodology, statistical results, figures, and reproducibility instructions are in the **[RCT-Reviewer Validation repository](https://github.com/RCT-Reviewer/Validation)** (validation harness v4.0).

---

## 🧠 Architecture & Models

RCT-Reviewer preserves the machine learning core of the original RobotReviewer while modernizing the runtime and interface.

### ML pipeline

1. **PDF parsing:** PyMuPDF (`fitz`) extracts text and spaCy segments sentences. No Java or GROBID service is required.
2. **Feature extraction:** `HashingVectorizer` (scikit-learn) converts text into high-dimensional sparse matrices.
3. **Risk-of-Bias and PICO models:** Original RobotReviewer `.joblib` / `.npz` model artifacts are used unchanged. The RoB model weights are verified byte-identical to the original repository.
4. **RCT screening classifier:** The restored **full SVM+CNN ensemble** is the normal pipeline:
   * **SVM component:** `MiniClassifier` loads the original pre-trained `.npz` weights.
   * **CNN ensemble:** All ten original CNN HDF5 weight files (`rct/cnn0.h5`–`rct/cnn9.h5`) are executed through a NumPy forward pass in `rct_reviewer/ml/cnn_runner.py`; TensorFlow/Keras is not required.
   * **Publication-type feature (`ptyp`):** Optional MEDLINE publication-type metadata enables the full **SVM+CNN+ptyp** mode. PDF uploads default to **SVM+CNN without ptyp**, matching the original `pdf_annotate` behavior.
5. **Fallback behavior:** If CNN weights cannot be downloaded, the app warns the user and temporarily uses a reduced SVM fallback while retrying later. Normal operation uses the full SVM+CNN ensemble.

### Model weights and storage

* The base `.joblib` / `.npz` models and the ten original CNN `.h5` weights (about 111 MB, under `rct/`) are hosted at **[huggingface.co/Aurumz/RCT-Reviewer](https://huggingface.co/Aurumz/RCT-Reviewer)**.
* `app2.py` fetches models from Hugging Face Hub and falls back to GitHub media URLs if any CNN file is unavailable.
* Legacy `.pickle` / `.pck` weights are available at **[huggingface.co/Aurumz/RCT-Reviewer-pickle](https://huggingface.co/Aurumz/RCT-Reviewer-pickle)** for `app1.py`.

<details>
<summary><b>Maintainer note: re-upload CNN weights to Hugging Face</b></summary>

After authenticating with `hf auth login`:

```bash
python miscellanous/upload_cnn_to_hf.py
```

This uploads the ten CNN HDF5 files and vocabulary map under `rct/` in `Aurumz/RCT-Reviewer`.
</details>

---

## 🔄 Differences from Original RobotReviewer

The ML models and their reported accuracy are preserved; the main changes are in infrastructure and packaging.

| Feature | Original RobotReviewer (2022 snapshot; 2016–17 models) | RCT-Reviewer v4.0 |
| :--- | :--- | :--- |
| **Interface** | Flask + React | **Streamlit** (pure Python) |
| **PDF Parsing** | GROBID (requires Java/Docker) | **PyMuPDF** (native Python) |
| **Task Queue** | Celery + RabbitMQ | **Synchronous** (local execution) |
| **Data Models** | MultiDict | **Pydantic** |
| **Deployment** | Docker Compose | **Local Streamlit run** or hosted Streamlit app |
| **ML Core** | SVM + CNN + publication-type ensemble | **Same weights (same):** SVM + CNN (NumPy forward pass) + optional ptyp |
| **Underlying ML Research** | Original ML models trained on 12,808 RCT PDFs | Preserves the same trained models and weights **(same)** |
| **Risk of Bias Accuracy** | ~71.0% agreement accuracy vs expert consensus | **~71.0% (same)**; identical RoB model weights verified Tier C; external validation 60.7–76.4% human concordance, κ 0.13–0.49 (Tier E, n=331) |
| **Supporting Text Precision** | ~87% precision for rationale extraction | **~87% (same)**; same extraction models retained |
| **Supporting Text Recall** | ~90% recall | **~90% (same)**; same extraction models retained |
| **Model Storage** | Pickle / HDF5 / NPZ | Joblib / NPZ / legacy compatibility modes |
| **Ablation experiment (comparison only; not the tool pipeline)** | Full ensemble F1 0.969 stored / 0.972 live | We also tested the original SVM classifier alone: F1 0.925 (Tier B); RCT-Reviewer runs the full SVM+CNN(+ptyp) ensemble |
| **Compatibility** | Compatible with Python 3.6 | Modernized for **Python 3.12** |

### Note on the restored SVM+CNN ensemble

RCT-Reviewer executes the original **SVM+CNN ensemble** by loading the ten original CNN HDF5 weight files and running their forward pass in NumPy (`rct_reviewer/ml/cnn_runner.py`); TensorFlow/Keras is not required. The full SVM+CNN ensemble is the normal pipeline and is used by default. The refactored SVM component is bit-identical to the original code, and the live CNN/full ensemble reproduces stored 2016 outputs at **99.2% / 99.5%** decision agreement. If CNN weights cannot be downloaded, the app warns the user and temporarily uses a reduced SVM fallback while retrying later; normal operation uses the full ensemble. `RCTRobot.predict(..., ptyp=...)` also supports the full **SVM+CNN+ptyp** ensemble when MEDLINE publication-type tags are available.

---

## 🛠️ Installation & Usage

### Prerequisites

* **Python 3.12** — required.
* **Git** — for cloning the repository.
* **Git LFS** — required only for the local `app.py` and `app1.py` modes.
* **Internet connection** — required for `app2.py` to download models from Hugging Face Hub on first launch.

### Recommended local mode: `app2.py` (Hugging Face Hub)

This is the recommended and default local mode. It downloads model files from Hugging Face Hub and does **not** require `git lfs pull`.

```bash
git clone https://github.com/aurumz-rgb/RCT-Reviewer.git
cd RCT-Reviewer

python3.12 -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
python -m spacy download en_core_web_sm

python -m streamlit run rct_reviewer/app2.py
```

### Other local modes

<details>
<summary><b>Mode 1: app.py — modernized local storage (.joblib + .npz)</b></summary>

Uses compressed `.joblib` and `.npz` files. Requires downloading model weights via Git LFS.

```bash
git lfs install
git lfs pull
python -m streamlit run rct_reviewer/app.py
```
</details>

<details>
<summary><b>Mode 2: app1.py — legacy local storage (.pickle + .pck + .npz)</b></summary>

Uses the original legacy `.pickle`, `.pck`, and `.npz` files. Also requires Git LFS.

```bash
git lfs install
git lfs pull
python -m streamlit run rct_reviewer/app1.py
```
</details>

---

## 🚨 Troubleshooting

**Q: I get `FileNotFoundError: data/pico/P_model.npz`**  
**A:** You likely skipped Git LFS. Run `git lfs pull` to download the model weights. Git LFS is only required for `app.py` and `app1.py`, not `app2.py`.

**Q: I get `ModuleNotFoundError: No module named 'rct_reviewer'`**  
**A:** Run the command from the repository root, or set your `PYTHONPATH`:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

**Q: I get `Can't find model 'en_core_web_sm'`**  
**A:** Download the spaCy model:

```bash
python -m spacy download en_core_web_sm
```

---

## 📂 Project Structure

```text
RCT-Reviewer/
├── rct_reviewer/
│   ├── app.py              # Modernized local mode (.joblib + .npz)
│   ├── app1.py             # Legacy local mode (.pickle + .pck)
│   ├── app2.py             # Recommended mode (Hugging Face Hub)
│   ├── config.py
│   ├── core/
│   │   ├── models.py
│   │   └── pdf_parser.py
│   ├── ml/
│   │   ├── classifier.py
│   │   ├── cnn_runner.py   # NumPy forward pass for the 10 original CNNs
│   │   ├── rct_robot.py    # RCT screening ensemble + ptyp support
│   │   ├── bias_robot.py   # Risk-of-Bias model
│   │   ├── pico_robot.py   # PICO extraction model
│   │   └── lexicons.py
│   └── nlp/
│       └── abbreviation.py
├── data/                   # Model artifacts / compatibility files
├── assets/
├── miscellanous/           # Model conversion and Hugging Face upload scripts
├── requirements.txt
├── CITATION.cff
└── README.md
```

---

## 📚 Citation

If you use RCT-Reviewer in research, please cite RCT-Reviewer v4.0, the original RobotReviewer paper, and the relevant original evaluation studies listed below.

**RCT-Reviewer v4.0**

Sahu, V. (2026). *RCT-Reviewer: A Modernized, Standalone Tool for Automated Analysis of Clinical Trials (RCTs)*. Zenodo. https://doi.org/10.5281/zenodo.20618338

```bibtex
@software{RCT-Reviewer,
  author    = {Sahu, V.},
  title     = {RCT-Reviewer: A Modernized, Standalone Tool for Automated Analysis of Clinical Trials (RCTs)},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20618338},
  url       = {https://doi.org/10.5281/zenodo.20618338}
}
```

**Original RobotReviewer**

Marshall IJ, Kuiper J, Banner E, Wallace BC. “Automating Biomedical Evidence Synthesis: RobotReviewer.” *Proceedings of the Conference of the Association for Computational Linguistics (ACL)*. 2017:7–12.

### References

1. Marshall IJ, Kuiper J, Wallace BC. RobotReviewer: evaluation of a system for automatically assessing bias in clinical trials. *Journal of the American Medical Informatics Association*. 2016;23(1):193–201. [doi](http://dx.doi.org/10.1093/jamia/ocv044)
2. Soboczenski F, et al. Machine learning to help researchers evaluate biases in clinical trials: a prospective, randomized user study. *BMC Medical Informatics and Decision Making*. 2019;19(1):96. [doi](http://dx.doi.org/10.1186/s12911-019-0814-z)
3. Nussbaumer-Streit B, et al. Automating risk of bias assessment in systematic reviews: a real-time mixed methods comparison of human researchers to a machine learning system. *BMC Medical Research Methodology*. 2022;22:160. [doi](http://dx.doi.org/10.1186/s12874-022-01649-y)
4. Marshall I, Kuiper J, Wallace B. Automating Risk of Bias Assessment for Clinical Trials. *IEEE Journal of Biomedical and Health Informatics*. 2015;19(4):1406–1412. [doi](http://dx.doi.org/10.1109/JBHI.2015.2431314)

---

## Contributing

<img src="assets/main_logo_zoomed.png" width="110" align="right" alt="RCT-Reviewer logo" />

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to suggest additions or changes.

<a href="https://github.com/aurumz-rgb/RCT-Reviewer/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=aurumz-rgb/RCT-Reviewer" />
</a>

---

## Acknowledgements

RCT-Reviewer is a modernized version of the original [RobotReviewer](https://github.com/ijmarshall/robotreviewer). I extend my sincere gratitude to the original authors: **Iain J. Marshall, Joël Kuiper, Edward Banner, and Byron C. Wallace** for their foundational work in biomedical NLP and for releasing the project as open source. See the original RobotReviewer paper [1] and related publications [2–4] for the model development and evaluation studies.

---

## License

[![GNU GPL v3 License](https://www.gnu.org/graphics/gplv3-with-text-136x68.png)](https://www.gnu.org/licenses/gpl-3.0.en.html)

This project is a derivative work of [RobotReviewer](https://github.com/ijmarshall/robotreviewer) and is distributed under the **GNU General Public License v3.0**.
