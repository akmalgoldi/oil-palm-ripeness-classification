from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import numpy as np
import tensorflow as tf


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: list[str],
) -> dict:
    # 1. Calculate loss & accuracy directly via evaluate
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    # 2. Extract true labels and predictions
    y_true = []
    y_pred_probs = []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_pred_probs.append(probs)
        y_true.append(labels.numpy())

    y_true = np.concatenate(y_true, axis=0)
    y_pred_probs = np.concatenate(y_pred_probs, axis=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 3. Compute metrics
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    labels_list = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_list)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_list,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels_list,
        target_names=class_names,
        zero_division=0,
    )

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(precision_weighted),
        "weighted_recall": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
        "confusion_matrix": cm,
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "y_true": y_true,
        "y_pred": y_pred,
    }
