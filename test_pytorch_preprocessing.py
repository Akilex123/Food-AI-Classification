from pytorch_preprocessing import create_dataloader


for split in ["training", "validation", "evaluation"]:
    loader = create_dataloader(split)

    images, labels = next(iter(loader))

    print(f"\nSkup: {split}")
    print("Broj fotografija:", len(loader.dataset))
    print("Dimenzije:", images.shape)
    print("Dimenzije oznaka:", labels.shape)
    print("Broj kategorija:", len(loader.dataset.classes))