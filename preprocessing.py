from pathlib import Path
import tensorflow as tf

DATA_DIR = Path("data")

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 32

SEED = 42

def load_dataset(split, shuffle=False):
    dataset_path = DATA_DIR / split

    dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        labels="inferred",
        label_mode="int",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED
    )

    return dataset