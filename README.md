
<p align="center">
  <img src="assets/banner_transparent.png" alt="Banner" width="650">
</p>

![Python](https://img.shields.io/badge/python-3.12-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![License](https://img.shields.io/badge/license-GPL%20v3.0-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20618338.svg)](https://doi.org/10.5281/zenodo.20618338)
[![Version](https://img.shields.io/badge/version-v4.0-8A2BE2)](https://github.com/aurumz-rgb/RCT-Reviewer/releases/tag/v4.0)
[![Maintained](https://img.shields.io/badge/maintained-yes-success)](https://github.com/aurumz-rgb/RCT-Reviewer/graphs/commit-activity)
[![CI](https://github.com/RCT-Reviewer/RCT-Reviewer-Online/actions/workflows/ci.yml/badge.svg)](https://github.com/RCT-Reviewer/RCT-Reviewer-Online/actions/workflows/ci.yml)
![Open Source Love](https://badges.frapsoft.com/os/v1/open-source.svg?v=103)


**RCT-Reviewer** is a modernized, standalone version of [RobotReviewer](https://github.com/ijmarshall/robotreviewer), designed as a third-party reference tool for Risk of Bias assessment. It builds upon RobotReviewer’s original machine learning models trained on 12,808 randomized controlled trials (RCTs).

---

## ⚛️ Why use RCT-Reviewer?

RCT-Reviewer is designed as a **Third-Party Tiebreaker Reference** for systematic reviews. Standard guidelines require two independent human reviewers; when they disagree, this tool provides an instant, objective, and data-driven third opinion to resolve ties.

*   **Near-Human Accuracy**: The system achieves **71.0% accuracy** for Risk of Bias judgments, performing within **<8% of human expert consensus** (which stands at 78.3%) [1].

*   **Highly Precise Extraction**: In a randomized Cochrane user trial, the models demonstrated **87% Precision** and **90% Recall** for identifying the exact text snippets supporting the bias judgment [2].

*   **Validated Acceptance**: Real-world feasibility studies show that human reviewers accept the tool's judgments at a rate equal to that of their human peers (Risk Ratio 1.02) [3].

*   **Rigorous Methodology**: Developed by Marshall, Kuiper, and Wallace, the models were trained on **12,808 clinical trial PDFs** using "distant supervision" to ensure high-quality classification without prohibitive manual labeling costs [1,4].


---

## ⚙️ Validation

RCT-Reviewer has been independently validated against the original RobotReviewer implementation (2022 master snapshot) using a dedicated **five-tier validation harness**.

* **Predictive validity (full SVM+CNN+ptyp ensemble):** On 751 human-labelled Clinical Hedges records, the restored full SVM+CNN+ptyp ensemble achieved **96.8% accuracy**, 98.1% sensitivity, 95.1% specificity, **0.972 F1**, **0.935 Cohen's κ** and ROC AUC **0.987** (stored 2016 full ensemble 0.986). The PDF mode used in this app (SVM+CNN without publication-type features) achieves **95.2% accuracy, 0.957 F1, κ 0.903, AUC 0.982**. RCT-Reviewer runs the full SVM+CNN ensemble by default.
* **Benchmark scope caveat:** Clinical Hedges ground truth (`hedges_is_rct=1`) requires a rigorous treatment RCT assessed from full text (original article, treatment purpose, random allocation, ≥80% follow-up, analysis consistent with design), not merely any report of a randomised trial. RCT-Reviewer's production target is a broader RCT-report screening task; some benchmark disagreements reflect this scope difference.
* **RobotReviewer fidelity:** The refactored SVM component reproduces the executed original **bit-identically** — **751/751 records**, max |Δ| = 0.0. The original CNN ensemble runs live via a NumPy forward pass and reproduces stored 2016 CNN/full-ensemble decisions at **99.2% / 99.5%** agreement (κ 0.984 / 0.989). The live full ensemble vs stored 2016 full ensemble difference is not statistically significant (McNemar p = 0.625).
* **Risk-of-Bias fidelity:** **100% agreement** with the original across 6,018 document × domain comparisons (κ = 1.0), including identical sentence scores and identical vectorizer matrices on 14/14 probes.
* **Ablation experiment (comparison only; not the deployed pipeline):** We also tested the original SVM classifier alone against the full ensemble: full ensemble F1 **0.972** vs **0.925** for the SVM-classifier-alone experiment (ΔF1 −0.046, 95% CI −0.064 to −0.030). In stored transitions, adding the CNN contributes more of the net gain than adding ptyp (net +28 vs +11 correct decisions).
* **PDF robustness:** **1,000/1,000 PDFs** parsed successfully, with median processing time 1.57 seconds per PDF; parse time scales linearly with length (Pearson r = 0.97, max 4.05 s).
* **External human validation (Tier E, Tian 2024, n=331 open-access trials):** concordance **60.7–76.4%** across the four RoB domains (κ 0.25/0.21/0.49/0.13). Original deposited labels on the same subset are higher (concordance 61.3–84.0%, κ 0.24–0.60); the gap is consistent with PDF source (open-access PMC vs publisher PDFs) and parser differences; implementation differences were ruled out on identical text.
* **Human-reference control:** on identical PMC text, the original code (2022 master snapshot) agrees with RCT-Reviewer on **100.0%** of domain judgements; cross-source agreement vs the original's deposited publisher-PDF labels is **78.7%**.
* **Ablation baseline detail (Tier A; experiment only):** We also tested the original SVM classifier alone — sensitivity 94.1, specificity 88.1, accuracy 91.5, PPV 91.1, NPV 92.1, F1 0.925, κ 0.826, ROC AUC 0.9658, out-of-fold Brier score 0.068.


The complete methodology, reproducibility data, statistical results and validation outputs are available in the **[RCT-Reviewer Validation repository](https://github.com/RCT-Reviewer/Validation)**.

---

##  Architecture & Models

This project preserves the machine learning core of the original RobotReviewer while modernizing the infrastructure.

### The ML Pipeline
1.  **PDF Parsing**: Uses **PyMuPDF (fitz)** to extract text and **spaCy** to segment sentences. No Java/GROBID dependency required.
2.  **Feature Extraction**: Uses `HashingVectorizer` (scikit-learn) to convert text into high-dimensional sparse matrices.
3.  **Classification**:
    * **SVM component**: `MiniClassifier`, a lightweight linear SVM wrapper that loads pre-trained `.npz` weights as part of the screening ensemble.
    * **CNN Ensemble**: All ten original CNN HDF5 models are executed through a NumPy forward pass (`rct_reviewer/ml/cnn_runner.py`), so no TensorFlow/Keras is required. The full SVM+CNN ensemble is the normal pipeline and is used by default. If CNN weights cannot be downloaded, the app warns the user and temporarily uses a reduced SVM fallback while retrying later.
    * **Ablation experiment (comparison only):** We also tested the original SVM classifier alone; dropping the CNN lowers screening F1 from 0.972 to 0.925 (validated in Tier B). This experiment is not a mode of RCT-Reviewer's validated pipeline.

### Model Redistribution Note
This repository contains joblib-converted model artifacts originally developed in RobotReviewer. The old pickle model files were compressed and redistributed into `.joblib` format using the `convert_models.py` script and respective directories to ensure better compatibility and smaller file sizes for modern Python environments.


<img src="assets/huggingface.png" width="90" align="right" />

### Hugging Face Repository

The users can access the RCT-Reviewer Hugging Face Repository at:
[huggingface.co/Aurumz/RCT-Reviewer](https://huggingface.co/Aurumz/RCT-Reviewer)

The repository hosts the base `.joblib`/`.npz` models and the ten original CNN `.h5` weights (about 111 MB, under `rct/`). To re-upload the CNN weights after authenticating with `hf auth login`:

```bash
python miscellanous/upload_cnn_to_hf.py
```

`app2.py` downloads the complete full ensemble from Hugging Face; if any `.h5` file is not present there, it falls back to the GitHub media URLs.


<details>
<summary><b>📂 Project File Structure</b></summary>

```text
PROJECT ARCHITECTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│
├── 🚀 Entry point detected
│
├── 📁 File Structure
├── 📄 .dockerignore
├── 📄 .gitattributes
├── 📄 .gitignore
├── 📄 .zenodo.json
├── 📄 INFO.md
├── 📄 LFS push:pull guide.md
├── 📄 LICENSE.txt
├── 📄 README.md
├── 📄 convert_models.py
│
├── 📁 data/
│   ├── 📁 bias/
│   │   ├── 📄 bias_doc_level.npz
│   │   ├── 📄 bias_sent_level.npz
│   │   ├── 📄 bias_ab.npz
│   │   ├── 📄 bias_prob_clf.pck
│   │   ├── 📄 domain_clf.pck
│   │   ├── 📄 overall_clf.pck
│   │   ├── 📄 drugbank.pck
│   │   └── 📁 humans/
│   │       ├── 📄 AC.hdf5 / AC.json / AC.pickle
│   │       ├── 📄 BOA.hdf5 / BOA.json / BOA.pickle
│   │       ├── 📄 BPP.hdf5 / BPP.json / BPP.pickle
│   │       └── 📄 RSG.hdf5 / RSG.json / RSG.pickle
│   ├── 📁 pico/
│   │   ├── 📄 I_idf.npz / I_model.npz
│   │   ├── 📄 O_idf.npz / O_model.npz
│   │   ├── 📄 P_idf.npz / P_model.npz
│   ├── 📁 rct/
│   │   ├── 📄 rct_svm_weights.npz
│   │   ├── cnn0.h5 ... cnn9.h5 (executed via NumPy)
│   │   ├── cnn_vocab_map.joblib
│   │   └── ...
│   └── 📁 vocab/
│       └── 📄 embeddings.200d.trimmed.npz
│
├── 📁 rct_reviewer/
│   ├── 📄 __init__.py
│   ├── 📄 app.py (Joblib Mode)
│   ├── 📄 app1.py (Pickle Mode)
│   ├── 📄 app2.py (HF Hub Mode)
│   ├── 📄 config.py
│   ├── 📁 processors/ (bias_robot, pico_robot, rct_robot)
│   └── 📁 ui/ (streamlit components)
│
└── 📄 requirements.txt
```
</details>

---

## 🔄 Differences from Original RobotReviewer


| Feature | Original RobotReviewer (2022 master snapshot) | RCT-Reviewer |
| :--- | :--- | :--- |
| **Interface** | Flask + React | **Streamlit** (Pure Python) |
| **PDF Parsing** | GROBID (Requires Java/Docker) | **PyMuPDF** (Native Python) |
| **Task Queue** | Celery + RabbitMQ | **Synchronous** (Local execution) |
| **Data Models** | MultiDict | **Pydantic** |
| **Deployment** | Docker Compose | **Local Streamlit Run** |
| **ML Core** | SVM + CNN + publication-type ensemble | **Same Weights**: SVM + CNN (NumPy forward pass) + ptyp |
| **Validated Live vs Stored Ensemble** | Stored 2016 reference | 99.5% decision agreement (κ 0.989) |
| **Core Purpose** | Automated Risk of Bias assessment for RCTs | Modernized standalone implementation for automated Risk of Bias assessment |
| **Underlying ML Research** | Original ML models trained on 12,808 RCT PDFs | Preserves the same trained ML models and weights |
| **Risk of Bias Accuracy** | ~71.0% agreement accuracy vs expert consensus | Identical RoB model weights (verified Tier C); 60.7–76.4% human concordance, κ 0.13–0.49 (Tier E, n=331) |
| **Supporting Text Precision** | ~87% precision for rationale extraction | Same extraction models retained |
| **Supporting Text Recall** | ~90% recall | Same extraction models retained |
| **Model Storage** | Pickle / HDF5 / NPZ | Joblib / NPZ / legacy compatibility modes |
| **Ablation experiment (comparison only; not the tool pipeline)** | Full ensemble F1 0.969 stored / 0.972 live | We also tested the original SVM classifier alone: F1 0.925 (Tier B); RCT-Reviewer runs the full SVM+CNN(+ptyp) ensemble |
| **Compatibility** | Compatible with Python 3.6 | Modernized for Python 3.12 |


### Note on the restored SVM+CNN ensemble

RCT-Reviewer executes the original **SVM+CNN ensemble** by loading the ten original CNN HDF5 weight files and running their forward pass in NumPy (`rct_reviewer/ml/cnn_runner.py`); TensorFlow/Keras is not required. The refactored SVM component is bit-identical to the original code, and the live CNN/full ensemble reproduces the stored 2016 outputs at 99.2% / 99.5% decision agreement. If CNN weights cannot be downloaded, the app warns the user and temporarily uses a reduced SVM fallback while retrying later; normal operation uses the full ensemble. As an ablation experiment (not the tool's pipeline), we also tested the original SVM classifier alone (F1 0.972 → 0.925, Tier B). `RCTRobot.predict(..., ptyp=...)` also supports the original **SVM+CNN+ptyp** ensemble when MEDLINE publication-type tags are available; the web app exposes this as an optional selector (PDF uploads default to SVM+CNN without ptyp, matching the original `pdf_annotate` behavior).


---

**This repository allows users to run RCT-Reviewer locally by downloading the required model files (`.joblib`, `.pickle`, `.pck`) using Git Large File Storage (LFS) or running directly via Hugging Face Hub integration.**

> **Online Deployment:** The default hosted version at [rct-reviewer.streamlit.app](https://rct-reviewer.streamlit.app) uses `app2.py` (Hugging Face Hub). The repository for the online deployment is [RCT-Reviewer/RCT-Reviewer-Online](https://github.com/RCT-Reviewer/RCT-Reviewer-Online).


---


## Prerequisites

Before you begin, ensure you have the following installed:

1.  **Python 3.12**: This project is optimized for the latest Python version.
2.  **Git**: For cloning the repository.
3.  **Git LFS (Large File Storage)**: Required if you plan to run the offline modes (`app.py` or `app1.py`) to download pre-trained ML model weights.

> **⚠️ Note:** This project strictly requires **Python 3.12**. It has been tested and verified to work perfectly on this version. 

---

## 🛠️ Installation & Usage 

This repository contains the main model files along with the code required to run RCT-Reviewer. There are three ways to run this application locally:

1.  **app.py**: Uses `.joblib` and `.npz` files (Modernized local storage).
2.  **app1.py**: Uses `.pickle`, `.pck`, and `.npz` files (Legacy local storage).
3.  **app2.py**: Connects to the Hugging Face Hub repository [`Aurumz/RCT-Reviewer`] (No large local files needed).

[**Recommended to run app2.py over other .py to run latest version.**]

### General Setup (Required for all modes)

Clone the repository and set up the virtual environment:

```bash
git clone https://github.com/aurumz-rgb/RCT-Reviewer.git
cd RCT-Reviewer

# Create virtual environment
python3.12 -m venv .venv

# Activate it
# Linux / macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLP Model (Required for all modes)
python -m spacy download en_core_web_sm
```

---

### Running Specific Modes

Choose one of the following methods to run the app.
[**Recommended to run app2.py over other .py to run latest version.**]

<details>
<summary><b>Mode 1: app.py (.joblib Local)</b></summary>

This version uses compressed `.joblib` and `.npz` files. It requires downloading model weights via Git LFS.

**1. Pull Model Weights:**
```bash
git lfs install
git lfs pull
```

**2. Run:**
```bash
python -m streamlit run rct_reviewer/app.py
```
</details>

<details>
<summary><b>Mode 2: app1.py (Legacy .pickle Local)</b></summary>

This version uses the original `.pickle`, `.pck`, and `.npz` files. It also requires Git LFS.

**1. Pull Model Weights:**
```bash
git lfs install
git lfs pull
```

**2. Run:**
```bash
python -m streamlit run rct_reviewer/app1.py
```
</details>

<details>
<summary><b>Mode 3: app2.py (Default mode / Hugging Face Hub)</b></summary>

This version fetches models directly from the Hugging Face Hub. **You do not need to run `git lfs pull`**.

**1. Run:**
```bash
python -m streamlit run rct_reviewer/app2.py
```
*Note: This requires an active internet connection to fetch models from `Aurumz/RCT-Reviewer` on Hugging Face.*
</details>


---

###  Reproduce the Validation

For independent verification of predictive validity, model fidelity, ensemble ablation and PDF parsing robustness, see the **[RCT-Reviewer Validation repository](https://github.com/RCT-Reviewer/Validation)**.


---

## 🚨 Troubleshooting

**Q: I get `FileNotFoundError: data/pico/P_model.npz`**
**A:** You likely skipped the Git LFS step. Run `git lfs pull` to download the actual model weights (only required for `app.py` and `app1.py`).

**Q: I get `ModuleNotFoundError: No module named 'rct_reviewer'`**
**A:** Ensure you are running the command from the root directory, or set your `PYTHONPATH`:
```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

**Q: `Can't find model 'en_core_web_sm'`**
**A:** You forgot to download the spaCy model. Run:
```bash
python -m spacy download en_core_web_sm
```

---

## References

1. Marshall IJ, Kuiper J, Wallace BC. RobotReviewer: evaluation of a system for automatically assessing bias in clinical trials. Journal of the American Medical Informatics Association. 2016;23(1):193-201. [doi](http://dx.doi.org/10.1093/jamia/ocv044)

2. Soboczenski F, et al. Machine learning to help researchers evaluate biases in clinical trials: a prospective, randomized user study. BMC Medical Informatics and Decision Making. 2019;19(1):96. [doi](http://dx.doi.org/10.1186/s12911-019-0814-z)

3. Nussbaumer-Streit B, et al. Automating risk of bias assessment in systematic reviews: a real-time mixed methods comparison of human researchers to a machine learning system. BMC Medical Research Methodology. 2022;22:160. [doi](http://dx.doi.org/10.1186/s12874-022-01649-y)

4. Marshall I, Kuiper J, Wallace B. Automating Risk of Bias Assessment for Clinical Trials. IEEE Journal of Biomedical and Health Informatics. 2015;19(4):1406-1412. [doi](http://dx.doi.org/10.1109/JBHI.2015.2431314)



---

## Contributing  
<img src="assets/main_logo_zoomed.png" width="110" align="right" />

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to suggest additions or changes.

<a href="https://github.com/aurumz-rgb/RCT-Reviewer/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=aurumz-rgb/RCT-Reviewer" />
</a>

---

##  Acknowledgements

RCT-Reviewer is a modernized version of the original [RobotReviewer](https://github.com/ijmarshall/robotreviewer). I extend my sincere gratitude to the original authors: **Iain J. Marshall, Joël Kuiper, Edward Banner, and Byron C. Wallace** for their foundational work in biomedical NLP and for releasing the project as open-source.

I would also like to thank all contributors and collaborators involved in the RobotReviewer ecosystem, including the Cochrane Crowd and the research teams at UPenn, Northeastern, and UCL, whose efforts in data collection and model development made this tool possible.

Additionally, I would like to acknowledge the use of [RikaiCode](https://rikaicode.github.io) (Code Repository Context Generator) and [GLM-4.7](https://huggingface.co/zai-org/GLM-4.7), which were invaluable in analyzing and understanding the complex logic of the original [RobotReviewer](https://github.com/ijmarshall/robotreviewer) codebase, as well as assisting in the development and modernization of RobotReviewer.



---


## 📌 Citation

If you use this software in your research, please cite both RCT-Reviewer and the original RobotReviewer paper.

**RCT-Reviewer:**

Sahu, V. (2026). RCT-Reviewer: A Modernized, Standalone Tool for Automated Analysis of Clinical Trials (RCTs). Zenodo. https://doi.org/10.5281/zenodo.20618338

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

**Original RobotReviewer:**

Marshall IJ, Kuiper J, Banner E, Wallace BC. “Automating Biomedical Evidence Synthesis: RobotReviewer.” Proceedings of the Conference of the Association for Computational Linguistics (ACL). 2017 (July): 7–12.

```bibtex
@article{RobotReviewer2017,
  title    = "Automating Biomedical Evidence Synthesis: {RobotReviewer}",
  author   = "Marshall, Iain J and Kuiper, Jo{\"e}l and Banner, Edward and Wallace, Byron C",
  journal  = "Proceedings of the Conference of the Association for Computational Linguistics (ACL)",
  volume   = 2017,
  pages    = "7--12",
  month    = jul,
  year     = 2017,
}
```

---

[![GNU GPL v3 License](https://www.gnu.org/graphics/gplv3-with-text-136x68.png)](https://www.gnu.org/licenses/gpl-3.0.en.html)


This project is a derivative work of [RobotReviewer](https://github.com/ijmarshall/robotreviewer) and is distributed under the GNU GENERAL PUBLIC LICENSE v3.0.
