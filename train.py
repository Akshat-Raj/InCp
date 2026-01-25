import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import os

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

os.makedirs("weights", exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) 
])

train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)


#784 -> 128 -> 10
class NN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, 128) # Layer 1
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)    # Layer 2

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = NN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print(f"Training for {EPOCHS} epochs...")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {running_loss/len(train_loader):.4f}")


model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Accuracy on Test Set: {100 * correct / total:.2f}%")


print("\nExporting weights for C++ Engine...")

def export_layer(layer_name, weight_tensor, bias_tensor):

    w_flat = weight_tensor.detach().numpy().flatten()
    b_flat = bias_tensor.detach().numpy().flatten()

    # Save Weights
    w_filename = f"weights/{layer_name}_weights.txt"
    with open(w_filename, "w") as f:
        for w in w_flat:
            f.write(f"{w}\n")
    
    # Save Biases
    b_filename = f"weights/{layer_name}_biases.txt"
    with open(b_filename, "w") as f:
        for b in b_flat:
            f.write(f"{b}\n")
            
    print(f"Saved {layer_name}: {w_flat.size} weights, {b_flat.size} biases.")


export_layer("layer1", model.fc1.weight, model.fc1.bias)

export_layer("layer2", model.fc2.weight, model.fc2.bias)