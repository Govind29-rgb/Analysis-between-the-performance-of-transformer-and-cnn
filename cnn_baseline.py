"""CNN baseline for the from-scratch Vision Transformer on MNIST.

The Vision Transformer notebook:
https://colab.research.google.com/drive/1hEMDCcUaTDHE4IL_Mk2ny2I6eo78j4mt
This file is separate from the grocery-image scripts in this repository.

Same data and settings as the Vision Transformer: Adam, learning rate 0.001,
batch size 64, 5 epochs.

Result of one run in Google Colab (T4 GPU) on 10 December 2026:
    CNN baseline:        98.90% test accuracy (9890/10000), 105,866 parameters
    Vision Transformer:  97.57% test accuracy (9757/10000)
"""
import torch, torch.nn as nn, torchvision
from torch.utils.data import DataLoader

torch.manual_seed(0)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
to_tensor = torchvision.transforms.ToTensor()
train_dl = DataLoader(torchvision.datasets.MNIST('./data', train=True, download=True, transform=to_tensor), batch_size=64, shuffle=True)
test_dl = DataLoader(torchvision.datasets.MNIST('./data', train=False, download=True, transform=to_tensor), batch_size=256)

cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10)).to(device)
opt = torch.optim.Adam(cnn.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(5):
    cnn.train()
    for x, y in train_dl:
        opt.zero_grad()
        loss_fn(cnn(x.to(device)), y.to(device)).backward()
        opt.step()
    print('epoch', epoch + 1, 'done')

cnn.eval()
with torch.no_grad():
    correct = sum((cnn(x.to(device)).argmax(1) == y.to(device)).sum().item() for x, y in test_dl)
print(f'CNN baseline TEST accuracy: {correct / 100:.2f}% ({correct}/10000 MNIST test images)')
print('CNN parameters:', sum(p.numel() for p in cnn.parameters()))
