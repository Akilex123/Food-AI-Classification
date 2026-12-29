import tensorflow as tf

from model import create_model
from preprocessing import prepare_dataset


LEARNING_RATE = 0.001
EPOCHS = 10


def train_model():
    train_dataset = prepare_dataset("training")
    validation_dataset = prepare_dataset("validation")

    model = create_model()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath="models/best_model.keras",
            monitor="val_loss",
            save_best_only=True
        )
    ]

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    return model, history


if __name__ == "__main__":
    train_model()