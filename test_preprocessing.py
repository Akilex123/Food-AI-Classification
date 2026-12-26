from preprocessing import load_dataset

train_dataset = load_dataset("training", shuffle=True)

for images, labels in train_dataset.take(1):
    print("Dimenzije fotografija:", images.shape)
    print("Dimenzije oznaka:", labels.shape)
    print("Prvih 10 oznaka:", labels[:10].numpy())