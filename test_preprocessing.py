from preprocessing import load_dataset
from preprocessing import preprocess_dataset
from preprocessing import create_augmentation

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


