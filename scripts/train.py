from pathlib import Path
import time
import numpy as np
import pandas as pd
from tensorflow.keras import callbacks, optimizers
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent


def summarize_checkpoint(df_hist: pd.DataFrame, monitor: str = "val_loss") -> dict:
    """Ambil metrik tepat pada epoch checkpoint yang disimpan ModelCheckpoint(monitor='val_loss', mode='min')."""
    if df_hist.empty:
        raise ValueError("History DataFrame kosong.")
    finite = df_hist[monitor].replace([np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        row_idx = int(len(df_hist) - 1)
        ckpt_vloss = None
    else:
        row_idx = int(finite.idxmin())
        ckpt_vloss = round(float(df_hist.loc[row_idx, "val_loss"]), 4)

    row = df_hist.loc[row_idx]
    tr_loss = float(row["loss"])
    tr_acc = float(row["accuracy"])
    val_acc = float(row["val_accuracy"])
    return {
        "checkpoint_epoch": row_idx + 1,
        "checkpoint_val_loss": ckpt_vloss,
        "checkpoint_val_acc": round(val_acc, 4),
        "checkpoint_train_loss": round(tr_loss, 4) if np.isfinite(tr_loss) else None,
        "checkpoint_train_acc": round(tr_acc, 4),
        "checkpoint_gap": round(tr_acc - val_acc, 4),
    }


def checkpoint_selection_key(summary: dict) -> tuple[float, float]:
    """Kunci seleksi model berbasis epoch checkpoint aktual (bukan epoch puncak yang tidak disimpan)."""
    vloss = summary.get("checkpoint_val_loss")
    if vloss is None:
        return (-1.0, float("-inf"))
    return (float(summary["checkpoint_val_acc"]), -float(vloss))


def train_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int = 30,
    lr: float = 0.001,
    exp_name: str = "exp1_baseline",
    models_dir: Path | str | None = None,
    logs_dir: Path | str | None = None,
    verbose: int = 1,
    early_stopping: bool = False,
    patience: int = 3,
) -> tuple[tf.keras.callbacks.History, float]:
    models_dir = Path(models_dir or (ROOT / "models"))
    logs_dir = Path(logs_dir or (ROOT / "logs"))
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"{exp_name}.keras"
    log_path = logs_dir / f"{exp_name}_history.csv"

    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=0,
        ),
        callbacks.CSVLogger(str(log_path), separator=",", append=False),
    ]
    if early_stopping:
        cb_list.append(
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            )
        )

    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=cb_list,
        verbose=verbose,
    )
    duration = time.time() - start_time

    return history, duration

