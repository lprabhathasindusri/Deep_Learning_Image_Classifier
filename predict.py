import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

classes = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 10)

model.load_state_dict(torch.load("saved_models/resnet18_cifar10.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

img = Image.open("test.jpg").convert("RGB")
img = transform(img).unsqueeze(0)

with torch.no_grad():
    output = model(img)
    _, pred = torch.max(output, 1)

print("Prediction:", classes[pred.item()])