from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def create_mnist_dataloader(batch_size: int, train: bool = True) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    dataset = datasets.MNIST(
        root="./tmp", train=train, download=True, transform=transform
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=4,
        pin_memory=True,
    )