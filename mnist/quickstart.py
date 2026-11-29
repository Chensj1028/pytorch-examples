from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from main import Net, test, train


def main():
    torch.manual_seed(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")
    data_dir = Path(__file__).resolve().parents[1] / "data"
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # Use small subsets so the first run fits a short CPU practice session.
    # 使用少量样本，在 CPU 上快速走完一次训练和评估。
    train_data = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_data = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    train_loader = DataLoader(Subset(train_data, range(1024)), batch_size=64, shuffle=True)
    test_loader = DataLoader(Subset(test_data, range(512)), batch_size=64)

    model = Net().to(device)
    images, labels = next(iter(test_loader))
    model.eval()
    with torch.no_grad():
        outputs = model(images)
    print(f"Batch: images {tuple(images.shape)}, labels {tuple(labels.shape)}, outputs {tuple(outputs.shape)}")

    optimizer = torch.optim.Adadelta(model.parameters())
    settings = SimpleNamespace(log_interval=8, dry_run=False)
    train(settings, model, device, train_loader, optimizer, epoch=1)
    test(model, device, test_loader)


if __name__ == "__main__":
    main()
