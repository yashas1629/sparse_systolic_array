import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

SPARSITY = 80 # Change this each run: 0, 20, 40, 60, 80, 90

class UltimateMNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 16, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 10, bias=True)

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

print("=========================================================")
print("[1/4] Training PyTorch Model...")
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
train_loader  = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

model = UltimateMNISTNet()
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

model.train()
for batch_idx, (data, target) in enumerate(train_loader):
    optimizer.zero_grad()
    output = model(data)
    loss = criterion(output, target)
    loss.backward()
    optimizer.step()
    if batch_idx >= 300: break

print(f"\n[2/4] Applying Structured Pruning (Target: {SPARSITY}%)...")
w_fc1_fp32 = model.fc1.weight.detach().numpy()
b_fc1_fp32 = model.fc1.bias.detach().numpy()
scale_w1 = 127.0 / float(np.max(np.abs(w_fc1_fp32)))
w_fc1_int8 = np.clip(np.round(w_fc1_fp32 * scale_w1), -128, 127).astype(np.int8)

if SPARSITY > 0:
    for tile in range(4):
        r_start = tile * 4
        tile_weights = w_fc1_int8[r_start:r_start+4, :]
        col_magnitudes = np.sum(np.abs(tile_weights), axis=0)
        threshold = float(np.percentile(col_magnitudes, SPARSITY))
        for k in range(784):
            if col_magnitudes[k] <= threshold:
                w_fc1_int8[r_start:r_start+4, k] = 0

w_fc2_fp32 = model.fc2.weight.detach().numpy()
b_fc2_fp32 = model.fc2.bias.detach().numpy()
scale_w2 = 127.0 / float(np.max(np.abs(w_fc2_fp32)))
w_fc2_int8 = np.clip(np.round(w_fc2_fp32 * scale_w2), -128, 127).astype(np.int8)
b_fc1_int32 = np.round(b_fc1_fp32 * scale_w1 * 64.0).astype(np.int32)
b_fc2_int32 = np.round(b_fc2_fp32 * scale_w2).astype(np.int32)

test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
test_img, target_digit = test_dataset[0]
img_int8 = np.clip(np.round(test_img.numpy().flatten() * 64), -128, 127).astype(np.int8)

print("\n[3/4] Exporting Hybrid Hardware Assets...")
kept_groups = 0
with open("weights_fc1.hex", "w") as f:
    for tile in range(4):
        r_start = tile * 4
        valid_cols = []
        for k in range(784):
            w4 = [w_fc1_int8[r_start + r, k] for r in range(4)]
            if any(w != 0 for w in w4): valid_cols.append((k, w4))
        if not valid_cols:
            raise ValueError(f"Tile {tile} is completely empty at SPARSITY={SPARSITY}.")
        kept_groups += len(valid_cols)
        for i, (k, w4) in enumerate(valid_cols):
            eot = 1 if i == len(valid_cols) - 1 else 0
            header = (eot << 11) | k
            bitmask = sum([(1 if int(w) != 0 else 0) << idx for idx, w in enumerate(w4)])
            f.write(f"{header:03X}{bitmask:1X}{''.join([f'{int(w) & 0xFF:02X}' for w in w4])}\n")

with open("image.hex", "w") as f:
    for p in img_int8:
        f.write(f"{int(p) & 0xFF:02X}\n")

def sv_s32(val): return f"-32'sd{abs(int(val))}" if int(val) < 0 else f"32'sd{int(val)}"
def sv_s8(val): return f"-8'sd{abs(int(val))}" if int(val) < 0 else f"8'sd{int(val)}"

b1_str = ", ".join([sv_s32(b) for b in b_fc1_int32])
w2_str = ", ".join([sv_s8(w) for w in w_fc2_int8.flatten()])
b2_str = ", ".join([sv_s32(b) for b in b_fc2_int32])

sv_content = f"""package network_weights_pkg;
    const logic signed [31:0] bias_fc1 [0:15] = '{{{b1_str}}};
    const logic signed [7:0] weights_fc2 [0:159] = '{{{w2_str}}};
    const logic signed [31:0] bias_fc2 [0:9] = '{{{b2_str}}};
endpackage
"""
with open("network_weights_pkg.sv", "w") as f: f.write(sv_content)

actual_group_sparsity = 100.0 * (1.0 - kept_groups / 3136.0)
elem_zero_pct = 100.0 * float(np.mean(w_fc1_int8 == 0))

print("\n[4/4] GOLDEN HARDWARE REFERENCE")
fc1_raw = np.dot(w_fc1_int8.astype(np.int32), img_int8.astype(np.int32)) + b_fc1_int32
fc1_act_int8 = np.clip(np.maximum(0, fc1_raw) >> 7, 0, 127).astype(np.int8)
fc2_logits = np.dot(w_fc2_int8.astype(np.int32), fc1_act_int8.astype(np.int32)) + b_fc2_int32
predicted_digit = int(np.argmax(fc2_logits))
print(f"Target Sparsity       : {SPARSITY}%")
print(f"Actual Group Sparsity : {actual_group_sparsity:.2f}% ({kept_groups}/3136 lines)")
print(f"Element Zero Sparsity : {elem_zero_pct:.2f}%")
print(f"Target: {target_digit}, Predicted: {predicted_digit}")
print("=========================================================")