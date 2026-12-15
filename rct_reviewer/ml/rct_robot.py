# Author:
#   Vihaan Sahu <pteroisvolitans12@gmail.com>


import sys
import sklearn.linear_model

# Compatibility fix for old scikit-learn pickle files on Python 3.13+
if 'sklearn.linear_model.logistic' not in sys.modules:
    sys.modules['sklearn.linear_model.logistic'] = sklearn.linear_model

import json
import pickle
import joblib
import glob
import numpy as np
from pathlib import Path
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from rct_reviewer import get_data_path
from rct_reviewer.ml.classifier import MiniClassifier
from rct_reviewer.config import settings
import logging

log = logging.getLogger(__name__)


DEFAULT_CALIBRATION = {
    "thresholds": {
        "svm": {"balanced": 0.0, "precise": 0.5, "sensitive": -0.5},
        "svm_cnn": {"balanced": 0.0, "precise": 0.5, "sensitive": -0.5}
    },
    "scales": {
        "svm": {"mean": 0.0, "std": 1.0, "weight": 1.0},
        "cnn": {"mean": 0.0, "std": 1.0, "weight": 1.0},
        "ptyp": {"mean": 0.0, "std": 1.0}
    }
}

class RCTRobot:
    def __init__(self):
        log.info("Loading RCT models...")
        
        # Load SVM
        self.svm_clf = MiniClassifier('rct/rct_svm_weights.npz')
        self.svm_vectorizer = HashingVectorizer(binary=False, ngram_range=(1, 1), stop_words='english')
        
        # Load calibration JSON
        calib_path = get_data_path('rct/rct_model_calibration.json')
        if calib_path.exists():
            try:
                with open(calib_path, 'r') as f:
                    self.constants = json.load(f)
            except Exception as e:
                log.warning(f"Failed to load calibration JSON: {e}. Using defaults.")
                self.constants = DEFAULT_CALIBRATION
        else:
            log.warning("rct_model_calibration.json not found. Using defaults.")
            self.constants = DEFAULT_CALIBRATION
        
        # Load pickle/joblib calibration files
        self.calibration = {}
        pkl_files = [
            ('svm_cnn', 'rct/svm_cnn_calibration'),
            ('svm_cnn_ptyp', 'rct/svm_cnn_ptyp_calibration')
        ]
        
        for key, fname_base in pkl_files:
            if settings.use_joblib:
                fpath = get_data_path(fname_base + '.joblib')
                try:
                    self.calibration[key] = joblib.load(fpath)
                    log.info(f"Loaded Joblib calibration: {fpath.name}")
                except Exception as e:
                    log.warning(f"Could not load {fpath}: {e}")
            else:
                fpath = get_data_path(fname_base + '.pck')
                if fpath.exists():
                    try:
                        with open(fpath, 'rb') as f:
                            self.calibration[key] = pickle.load(f)
                        log.info(f"Loaded Pickle calibration: {fpath.name}")
                    except Exception as e:
                        log.warning(f"Could not load {fpath}: {e}")

        
        self.cnn_models = []
        self.vocab_map = None
        self._load_cnn()

    def _load_cnn(self):
        try:
            from rct_reviewer.ml.cnn_runner import CNNEnsemble
            self.cnn_runner = CNNEnsemble()
            self.cnn_models = self.cnn_runner.models
        except Exception as e:
            self.cnn_runner = None
            self.cnn_models = []
            log.warning(f"CNN ensemble unavailable: {e}. Using reduced SVM fallback (normal pipeline is the full SVM+CNN ensemble).")

    @staticmethod
    def _ptyp_mask(ptyp):
        if ptyp is None:
            return -1
        if isinstance(ptyp, (bool, np.bool_)):
            return int(ptyp)
        if isinstance(ptyp, (int, np.integer)) and int(ptyp) in (0, 1):
            return int(ptyp)
        if isinstance(ptyp, str):
            tags = [ptyp]
        elif isinstance(ptyp, (list, tuple, set)):
            tags = list(ptyp)
        else:
            return -1
        return 1 if any(tag in ("Randomized Controlled Trial", "D016449")
                        for tag in tags) else 0

    def predict(self, title: str, abstract: str, ensemble_type: str = "svm_cnn",
                threshold_type: str = "balanced", ptyp=None):
        text_ab = f"{title}\n\n{abstract}"

        X_ti = self.svm_vectorizer.transform([title])
        X_ab = self.svm_vectorizer.transform([text_ab])
        X_svm = hstack([X_ab, X_ti])
        svm_raw = float(self.svm_clf.decision_function(X_svm)[0])

        svm_scale = self.constants["scales"]["svm"]
        svm_score = (svm_raw - svm_scale["mean"]) / svm_scale["std"]
        ptyp_mean = self.constants["scales"]["ptyp"]["mean"]
        ptyp_std = self.constants["scales"]["ptyp"]["std"]
        ptyp_mask = self._ptyp_mask(ptyp)
        ptyp_score = 0.0 if ptyp_mask == -1 else (ptyp_mask - ptyp_mean) / ptyp_std

        if ensemble_type == "svm" or self.cnn_runner is None:
            score = svm_score
            model = "svm"
            if ptyp_mask != -1:
                score = svm_score + ptyp_score
                model = "svm_ptyp"
            thresholds = self.constants["thresholds"]
            threshold = thresholds.get(model, thresholds["svm"])[threshold_type]
            probability = float(1.0 / (1.0 + np.exp(-score)))
            return {
                "is_rct": bool(score >= threshold),
                "score": float(score),
                "probability": probability,
                "probability_calibrated": False,
                "model": model,
                "svm_score": float(svm_score),
                "ptyp_mask": ptyp_mask,
            }

        cnn_probs = self.cnn_runner.predict_proba([text_ab])[:, 0]
        cnn_scale = self.constants["scales"]["cnn"]
        cnn_model_scores = (cnn_probs - cnn_scale["mean"]) / cnn_scale["std"]
        cnn_score = float(np.mean(cnn_model_scores))

        svm_weight = float(self.constants["scales"]["svm"]["weight"])
        cnn_weight = float(cnn_scale["weight"])
        n_cnn = len(cnn_probs)
        svm_cnn_score = ((svm_score * svm_weight +
                          cnn_score * cnn_weight * n_cnn) /
                         (svm_weight + cnn_weight * n_cnn))

        score = svm_cnn_score + ptyp_score
        model = "svm_cnn_ptyp" if ptyp_mask != -1 else "svm_cnn"
        threshold = self.constants["thresholds"][model][threshold_type]

        probability = None
        probability_calibrated = False
        cal = self.calibration.get(model)
        if cal is not None:
            try:
                features = [svm_raw] + [float(x) for x in cnn_probs]
                if ptyp_mask != -1:
                    features.append(ptyp_mask)
                probability = float(cal.predict_proba([features])[0, 1])
                probability_calibrated = True
            except Exception as e:
                log.warning(f"{model} calibration failed: {e}")
        if probability is None:
            probability = float(1.0 / (1.0 + np.exp(-score)))

        return {
            "is_rct": bool(score >= threshold),
            "score": float(score),
            "probability": probability,
            "probability_calibrated": probability_calibrated,
            "model": model,
            "svm_score": float(svm_score),
            "cnn_score": float(cnn_score),
            "svm_cnn_score": float(svm_cnn_score),
            "ptyp_mask": ptyp_mask,
            "cnn_model_scores": [float(x) for x in cnn_model_scores],
        }
