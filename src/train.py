import tensorflow as tf
from src.config import MODELS_DIR, INITIAL_EPOCHS, FINE_TUNE_EPOCHS, FINE_TUNE_LR
from src.data import load_datasets
from src.model import build_model

def train_model():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_names = load_datasets()
    num_classes = len(class_names)

    print("Classes:", class_names)

    model, base_model = build_model(num_classes)

    checkpoint_path = MODELS_DIR / "best_model.keras"
    final_model_path = MODELS_DIR / "plant_disease_model_final.keras"

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(checkpoint_path),
        save_best_only=True,
        monitor="val_accuracy",
        mode="max"
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    model.summary()

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        callbacks=[checkpoint, early_stop]
    )

    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=[checkpoint, early_stop]
    )

    model.save(str(final_model_path))
    print(f"Training complete. Model saved at: {final_model_path}")