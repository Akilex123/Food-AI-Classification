from preprocessing import load_dataset
from preprocessing import preprocess_dataset
from preprocessing import create_augmentation
from preprocessing import prepare_dataset
from preprocessing import preprocess_single_image
from preprocessing import DATA_DIR

train_dataset = load_dataset("training", shuffle=True)
processed_dataset = preprocess_dataset(train_dataset)
augmentation = create_augmentation()


for images, labels in train_dataset.take(1):
    print("Dimenzije fotografija:", images.shape)
    print("Dimenzije oznaka:", labels.shape)
    print("Prvih 10 oznaka:", labels[:10].numpy())


for images, labels in processed_dataset.take(1):
    print("Dimenzije nakon obrade:", images.shape)
    print("Minimalna vrednost piksela:", images.numpy().min())
    print("Maksimalna vrednost piksela:", images.numpy().max())


for images, labels in train_dataset.take(1):
    augmented_images = augmentation(images, training=True)

    print("Originalne dimenzije:", images.shape)
    print("Dimenzije nakon augmentacije:", augmented_images.shape)

for split in ["training", "validation", "evaluation"]:
    dataset = prepare_dataset(split)

    for images, labels in dataset.take(1):
        print(f"\nSkup: {split}")
        print("Dimenzije fotografija:", images.shape)
        print("Dimenzije oznaka:", labels.shape)
        print("Opseg piksela:", images.numpy().min(), images.numpy().max())


sample_image = next((DATA_DIR / "training").rglob("*.jpg"))
processed_image = preprocess_single_image(sample_image)
print("\nTest pojedinacne fotografije:")
print("Dimenzije:", processed_image.shape)
print("Minimalna vrednost:", processed_image.min())
print("Maksimalna vrednost:", processed_image.max())