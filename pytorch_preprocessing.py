from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


DATA_DIR = Path("data")
IMAGE_SIZE = 224
BATCH_SIZE = 32
SEED = 42


class Food11Dataset(Dataset):
    def __init__(self, split, transform=None):
        self.transform = transform
        self.samples = []

        split_path = DATA_DIR / split

        self.classes = sorted(
            folder.name
            for folder in split_path.iterdir()
            if folder.is_dir()
        )

        self.class_to_idx = {
            name: index
            for index, name in enumerate(self.classes)
        }

        for category in self.classes:
            category_path = split_path / category

            for image_path in sorted(category_path.iterdir()):
                if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    self.samples.append(
                        (image_path, self.class_to_idx[category])
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            if self.transform:
                image = self.transform(image)

        return image, label


def get_transforms(training=False):
    operations = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]

    if training:
        operations.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, scale=(0.9, 1.1))
        ])

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return transforms.Compose(operations)


def create_dataloader(split, batch_size=BATCH_SIZE):
    training = split == "training"

    dataset = Food11Dataset(
        split=split,
        transform=get_transforms(training)
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=0
    )

    return loader