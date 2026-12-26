from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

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

def preprocess_dataset(dataset):
    dataset = dataset.map(
        lambda images, labels: (
            preprocess_input(images),
            labels
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset

def create_augmentation():
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1)
    ])

    return augmentation