"""Dataset loader for the chest X-ray binary classification task
(COVID-19 vs. non-COVID findings), ImageFolder-format."""

from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder


def get_transforms(image_size=224):
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(5),  # small — chest X-rays have a canonical orientation
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    eval_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return train_tf, eval_tf


def get_dataloaders(data_dir, image_size=224, batch_size=16, num_workers=2):
    train_tf, eval_tf = get_transforms(image_size)
    train_ds = ImageFolder(f"{data_dir}/train", transform=train_tf)
    val_ds = ImageFolder(f"{data_dir}/val", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, train_ds.classes
