"""Fixed TabICLv2 predictor adapted from the research project's TabICL wrapper."""

from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import numpy as np


class TabICLModel:
    def __init__(self, config, task_type, seed, device, threads, weights_dir=None):
        import torch
        from tabicl import TabICLClassifier, TabICLRegressor

        if version("tabicl") != config["version"]:
            raise ValueError(f"Install the pinned tabicl=={config['version']}")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("PyTorch cannot access CUDA. Run on CPU or install a CUDA build of PyTorch.")
        self.regression = task_type == "regression"
        checkpoint = config["regression" if self.regression else "classification"]
        if weights_dir is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo_id=config["repo_id"], revision=config["revision"],
                                        filename=checkpoint["file"]))
        else:
            path = Path(weights_dir) / checkpoint["file"]
        with path.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != checkpoint["sha256"]:
                raise ValueError(f"TabICL checkpoint hash does not match: {checkpoint['file']}")

        self.estimator = TabICLRegressor if self.regression else TabICLClassifier
        self.args = {"model_path": str(path), "allow_auto_download": False, "device": device,
                     "n_jobs": threads, "n_estimators": config["n_estimators"], "random_state": seed}
        self.info = {"checkpoint": checkpoint["file"], "sha256": checkpoint["sha256"],
                     "tabicl": config["version"], "torch": str(torch.__version__), "device": device,
                     "device_name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                     "numpy": version("numpy"), "pandas": version("pandas"), "sklearn": version("scikit-learn"),
                     "seed": seed, "threads": threads, "n_estimators": config["n_estimators"]}

    def predict(self, X_fit, y_fit, X_query):
        model = self.estimator(**self.args)
        model.fit(X_fit, y_fit)
        if self.regression:
            return model.predict(X_query)
        classes = np.asarray(model.classes_)
        expected = np.arange(len(np.unique(y_fit)))
        if not np.array_equal(np.sort(classes), expected):
            raise ValueError("TabICL classification output has unexpected classes")
        return model.predict_proba(X_query)[:, np.argsort(classes)]
