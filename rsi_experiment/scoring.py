"""TabArena metric conventions, shared by validation and final scoring."""

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, roc_auc_score, root_mean_squared_error


def score(task_type, y, predictions, class_count):
    prediction = np.asarray(predictions, dtype=float)
    if not np.isfinite(prediction).all() or not np.isfinite(y).all():
        raise ValueError("All predictions and labels must be finite")
    if task_type == "regression":
        if prediction.shape != (len(y),):
            raise ValueError("Wrong regression prediction shape")
        rmse = float(root_mean_squared_error(y, prediction))
        return {"metric": "rmse", "value": rmse, "loss": rmse,
                "mae": float(mean_absolute_error(y, prediction))}

    if prediction.shape != (len(y), class_count):
        raise ValueError("Wrong classification prediction shape")
    if (prediction < 0).any() or (prediction > 1).any() or not np.allclose(prediction.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid class probabilities")
    probabilities = np.clip(prediction, 1e-7, 1 - 1e-7)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    loss = float(log_loss(y, probabilities, labels=np.arange(class_count)))
    result = {"accuracy": float(accuracy_score(y, prediction.argmax(axis=1))), "log_loss": loss}
    if task_type == "binary":
        auc = float(roc_auc_score(y, prediction[:, 1]))
        return {"metric": "roc_auc", "value": auc, "loss": 1 - auc, **result}
    return {"metric": "log_loss", "value": loss, "loss": loss, **result}
