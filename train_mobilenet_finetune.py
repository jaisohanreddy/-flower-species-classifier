"""Transfer learning experiment: MobileNetV2 phase 2 (fine-tuning).

Loads the phase 1 model (frozen base + trained head), unfreezes only the top
MobileNetV2 blocks and continues training with a very low learning rate.
The split, seed and training-only augmentation are the same as phase 1, and
both models are evaluated on the exact same test set.

Input (read only, never modified):
    flower_mobilenet.keras
Outputs:
    flower_mobilenet_finetuned.keras
    training_history_mobilenet_finetuned.png
    classification_report_mobilenet_finetuned.txt
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score

# Same seed, augmentation, split and data pipeline as phase 1.
from train import SEED, build_augmentation
from train_mobilenet import CLASSES_PATH, load_split, make_dataset

# Unfreeze from the start of block 14 to the end of the base: the last 29
# layers (blocks 14, 15, 16 and the final Conv_1). Starting at a block
# boundary avoids training half of a block.
FINE_TUNE_FROM = "block_14_expand"
LEARNING_RATE = 1e-5
EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5
BASE_DIR = Path(__file__).resolve().parent
MODEL_IN = BASE_DIR / "flower_mobilenet.keras"
MODEL_OUT = BASE_DIR / "flower_mobilenet_finetuned.keras"
HISTORY_OUT = BASE_DIR / "training_history_mobilenet_finetuned.png"
REPORT_OUT = BASE_DIR / "classification_report_mobilenet_finetuned.txt"

tf.keras.utils.set_random_seed(SEED)


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def unfreeze_top_layers(model):
    """Make only the top MobileNetV2 layers trainable, except BatchNorm."""
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    names = [layer.name for layer in base.layers]
    start = names.index(FINE_TUNE_FROM)

    base.trainable = True
    for index, layer in enumerate(base.layers):
        if index < start:
            # Lower layers detect general edges and textures; keep them.
            layer.trainable = False
        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            # BatchNorm statistics were learned on ImageNet. Updating them
            # with small flower batches would shift every feature, so they
            # stay frozen (and run in inference mode).
            layer.trainable = False
    trainable_layers = [
        l.name for l in base.layers[start:] if l.trainable and l.weights
    ]
    return base, start, trainable_layers


def count_params(weights):
    return sum(int(np.prod(w.shape)) for w in weights)


def evaluate(model, dataset, labels):
    """Return loss, accuracy, macro F1 and predictions for a dataset."""
    loss, accuracy = model.evaluate(dataset, verbose=0)
    predictions = np.argmax(model.predict(dataset, verbose=0), axis=1)
    macro_f1 = f1_score(labels, predictions, average="macro")
    return loss, accuracy, macro_f1, predictions


def save_history_plot(history, phase1_val_loss, phase1_val_acc):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Training")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.axhline(phase1_val_acc, color="gray", linestyle="--",
                label="Phase 1 validation")
    plt.title("Accuracy (MobileNetV2 fine-tuning)")
    plt.xlabel("Fine-tuning epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Training")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.axhline(phase1_val_loss, color="gray", linestyle="--",
                label="Phase 1 validation")
    plt.title("Loss (MobileNetV2 fine-tuning)")
    plt.xlabel("Fine-tuning epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HISTORY_OUT, dpi=150)
    print(f"Saved {HISTORY_OUT.name}")
    plt.show()


def main():
    if not MODEL_IN.is_file():
        raise FileNotFoundError(
            f"{MODEL_IN.name} not found. Run `python train_mobilenet.py` first."
        )

    class_names, (train_p, train_y), (val_p, val_y), (test_p, test_y) = load_split()
    print(f"\nSplit sizes: train={len(train_p)}, val={len(val_p)}, test={len(test_p)}")

    with CLASSES_PATH.open(encoding="utf-8") as file:
        if json.load(file) != class_names:
            raise RuntimeError("classes.json does not match the dataset folders.")

    train_ds = make_dataset(train_p, train_y, augmentation=build_augmentation())
    val_ds = make_dataset(val_p, val_y)
    test_ds = make_dataset(test_p, test_y)

    # Load the phase 1 model. The file is only read; the fine-tuned model is
    # saved under a different name.
    model = tf.keras.models.load_model(MODEL_IN, compile=False)
    compile_model(model, LEARNING_RATE)

    # Phase 1 benchmark, measured here on the same validation and test sets.
    p1_val_loss, p1_val_acc, _, _ = evaluate(model, val_ds, val_y)
    p1_test_loss, p1_test_acc, p1_test_f1, _ = evaluate(model, test_ds, test_y)
    print("\nPhase 1 benchmark (before fine-tuning):")
    print(f"  validation loss {p1_val_loss:.4f}, accuracy {p1_val_acc:.4f}")
    print(f"  test accuracy {p1_test_acc:.4f}, macro F1 {p1_test_f1:.4f}")

    base, start, trainable_layers = unfreeze_top_layers(model)
    # Changing `trainable` only takes effect after compiling again.
    compile_model(model, LEARNING_RATE)
    print(f"\nUnfrozen from layer {start} ({FINE_TUNE_FROM}) of {len(base.layers)}."
          " Layers that will be updated (BatchNorm stays frozen):")
    print("  " + ", ".join(trainable_layers))
    print(f"Trainable parameters: {count_params(model.trainable_weights):,}"
          f" of {model.count_params():,}")
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks
    )

    ft_val_loss, ft_val_acc, _, _ = evaluate(model, val_ds, val_y)
    ft_test_loss, ft_test_acc, ft_test_f1, predictions = evaluate(
        model, test_ds, test_y
    )
    report = classification_report(
        test_y, predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=3,
        zero_division=0,
    )

    comparison = (
        f"{'':22s}{'Phase 1':>10s}{'Fine-tuned':>12s}\n"
        f"{'Validation loss':22s}{p1_val_loss:10.4f}{ft_val_loss:12.4f}\n"
        f"{'Validation accuracy':22s}{p1_val_acc:10.4f}{ft_val_acc:12.4f}\n"
        f"{'Test loss':22s}{p1_test_loss:10.4f}{ft_test_loss:12.4f}\n"
        f"{'Test accuracy':22s}{p1_test_acc:10.4f}{ft_test_acc:12.4f}\n"
        f"{'Test macro F1':22s}{p1_test_f1:10.4f}{ft_test_f1:12.4f}\n"
    )
    print("\nComparison on the same validation and test sets:")
    print(comparison)
    print("Classification report (fine-tuned, test set):")
    print(report)

    with REPORT_OUT.open("w", encoding="utf-8") as file:
        file.write("MobileNetV2 phase 2 (fine-tuned from "
                   f"{FINE_TUNE_FROM}, lr={LEARNING_RATE}), test set\n\n")
        file.write(comparison)
        file.write("\nClassification report (fine-tuned, test set):\n")
        file.write(report)
    print(f"Saved {REPORT_OUT.name}")

    model.save(MODEL_OUT)
    print(f"Saved {MODEL_OUT.name} ({MODEL_IN.name} was not modified)")

    save_history_plot(history, p1_val_loss, p1_val_acc)


if __name__ == "__main__":
    main()
