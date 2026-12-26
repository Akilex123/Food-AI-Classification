from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
import numpy as np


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

def prepare_dataset(split):
    is_training = split == "training"

    dataset = load_dataset(
        split,
        shuffle=is_training
    )

    if is_training:
        augmentation = create_augmentation()

        dataset = dataset.map(
            lambda images, labels: (
                augmentation(images, training=True),
                labels
            ),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = preprocess_dataset(dataset)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def preprocess_single_image(image):
    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = image.convert("RGB")

    image_array = tf.convert_to_tensor(
        np.array(image),
        dtype=tf.float32
    )

    image_array = tf.image.resize(
        image_array,
        IMAGE_SIZE,
        method="bilinear"
    )

    image_array = tf.expand_dims(image_array, axis=0)

    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_array
    )

    return image_array.numpy()