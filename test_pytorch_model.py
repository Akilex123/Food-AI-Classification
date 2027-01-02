import torch

from pytorch_model import create_model


model = create_model()
model.eval()

sample_input = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    output = model(sample_input)

print("Output shape:", output.shape)
print("Predicted class:", output.argmax(dim=1).item())
print("Trainable parameters:", sum(
    p.numel() for p in model.parameters() if p.requires_grad
))