import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

N = 5000

L   = torch.FloatTensor(N).uniform_(2.0, 10.0)
P   = torch.FloatTensor(N).uniform_(1000, 50000)
I   = torch.FloatTensor(N).uniform_(1e-5, 1e-3)
E   = torch.FloatTensor(N).uniform_(190e9, 210e9)
a   = torch.FloatTensor(N).uniform_(0.3, 0.7)

# General point load formula: δ = Pa²b²/3EIL
a_m = a * L
b_m = (1 - a) * L
delta = (P * a_m**2 * b_m**2) / (3 * E * I * L)

# Add 2%  noise
noise = torch.randn_like(delta) * 0.02 * delta
delta = delta + noise
delta = torch.clamp(delta, min=1e-9)

X = torch.stack([L, P, I, E, a], dim=1)   # [5000, 5]
y = delta.unsqueeze(1)                     # [5000, 1]

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"Deflection range: {y.min().item():.8f} to {y.max().item():.4f} m")

#log normalization
X_mean = X.mean(dim=0)
X_std  = X.std(dim=0)
X_norm = (X - X_mean) / X_std

y_log  = torch.log(y)
y_mean = y_log.mean()
y_std  = y_log.std()
y_norm = (y_log - y_mean) / y_std

print(f"Log deflection range: {y_log.min():.2f} to {y_log.max():.2f}")

#shuffeling data
idx    = torch.randperm(N)
X_norm = X_norm[idx]
y_norm = y_norm[idx]
y_real = y[idx]

#spliting data
split       = int(0.8 * N)
X_train, X_val = X_norm[:split], X_norm[split:]
y_train, y_val = y_norm[:split], y_norm[split:]
y_val_real     = y_real[split:]

# creating model
class ElevatedSurrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256,128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        # Xavier initialization
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)

model = ElevatedSurrogate()
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModel parameters: {n_params}")

def physics_consistency_loss(model, X_batch, y_mean, y_std):
    X_double = X_batch.clone()
    X_double[:, 1] = X_double[:, 1] + (torch.log(torch.tensor(2.0)) / X_std[1])

    pred_orig   = model(X_batch)
    pred_double = model(X_double)

    log2_normalized = torch.log(torch.tensor(2.0)) / y_std
    target = pred_orig + log2_normalized

    return ((pred_double - target)**2).mean()

loss_fn   = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=3000, eta_min=1e-6
)

train_losses  = []
val_losses    = []
phys_losses   = []

best_val_loss = float('inf')
patience      = 200
counter       = 0
best_epoch    = 0

BATCH_SIZE    = 256
PHYSICS_WEIGHT = 0.5

print("\nTraining...\n")

for epoch in range(3000):
    model.train()

    # mini-batch
    idx_batch = torch.randperm(split)[:BATCH_SIZE]
    X_batch   = X_train[idx_batch]
    y_batch   = y_train[idx_batch]

    optimizer.zero_grad()

    pred  = model(X_batch)
    mse   = loss_fn(pred, y_batch)
    phys  = physics_consistency_loss(model, X_batch, y_mean, y_std)
    loss  = mse + PHYSICS_WEIGHT * phys

    loss.backward()
    optimizer.step()
    scheduler.step()

    # validation
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val)
        val_loss = loss_fn(val_pred, y_val)

    train_losses.append(mse.item())
    val_losses.append(val_loss.item())
    phys_losses.append(phys.item())

    if val_loss.item() < best_val_loss:
        best_val_loss = val_loss.item()
        torch.save(model.state_dict(), 'best_elevated.pt')
        counter    = 0
        best_epoch = epoch
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping at epoch {epoch} | Best epoch: {best_epoch}")
            break

    if epoch % 300 == 0:
        print(f"Epoch {epoch:4d} | MSE: {mse.item():.6f} | "
              f"Physics: {phys.item():.6f} | Val: {val_loss.item():.6f} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")

model.load_state_dict(torch.load('best_elevated.pt'))
print(f"\nBest val loss: {best_val_loss:.6f}")

def r_squared(y_pred, y_true):
    ss_res = ((y_true - y_pred)**2).sum()
    ss_tot = ((y_true - y_true.mean())**2).sum()
    return (1 - ss_res / ss_tot).item()

model.eval()
with torch.no_grad():
    y_pred_norm = model(X_val)
    y_pred_log  = y_pred_norm * y_std + y_mean
    y_pred_real = torch.exp(y_pred_log)

rel_error = torch.abs(y_pred_real - y_val_real) / y_val_real * 100
r2        = r_squared(y_pred_real, y_val_real)

print(f"\n── Evaluation ──")
print(f"R² score:              {r2:.6f}  (1.0 = perfect)")
print(f"Mean relative error:   {rel_error.mean().item():.2f}%")
print(f"Median relative error: {rel_error.median().item():.2f}%")
print(f"Max relative error:    {rel_error.max().item():.2f}%")



class UncertaintyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 256),   nn.Tanh(), nn.Dropout(0.05),
            nn.Linear(256, 256), nn.Tanh(), nn.Dropout(0.05),
            nn.Linear(256, 256), nn.Tanh(), nn.Dropout(0.05),
            nn.Linear(256, 128),  nn.Tanh(),nn.Dropout(0.05),
            nn.Linear(128, 64),  nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

def predict_with_uncertainty(model, x, n_samples=100):
    model.train()
    with torch.no_grad():
        preds = torch.stack([model(x) for _ in range(n_samples)])
    return preds.mean(dim=0), preds.std(dim=0)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Elevated Beam Deflection Surrogate Model", fontsize=13, fontweight='bold')

# loss curve
axes[0,0].plot(train_losses, label='Train MSE',  linewidth=1, alpha=0.8)
axes[0,0].plot(val_losses,   label='Validation', linewidth=1, alpha=0.8)
axes[0,0].axvline(best_epoch, color='red', linestyle='--',
                  alpha=0.5, label=f'Best ({best_epoch})')
axes[0,0].set_xlabel("Epoch")
axes[0,0].set_ylabel("Loss (log scale)")
axes[0,0].set_title("Loss Curve")
axes[0,0].set_yscale('log')
axes[0,0].legend()

# physics consistency loss
axes[0,1].plot(phys_losses, color='green', linewidth=1, alpha=0.8)
axes[0,1].set_xlabel("Epoch")
axes[0,1].set_ylabel("Physics loss")
axes[0,1].set_title("Physics Consistency Loss")
axes[0,1].set_yscale('log')

# predicted vs actual
y_p = y_pred_real.numpy().flatten()
y_a = y_val_real.numpy().flatten()
axes[0,2].scatter(y_a, y_p, alpha=0.3, s=10)
mn, mx = y_a.min(), y_a.max()
axes[0,2].plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label=f'R²={r2:.4f}')
axes[0,2].set_xlabel("Actual deflection (m)")
axes[0,2].set_ylabel("Predicted deflection (m)")
axes[0,2].set_title("Predicted vs Actual")
axes[0,2].legend()

# error distribution (clipped for readability)
clipped = rel_error.numpy().flatten()
clipped = clipped[clipped < 50]   # show errors under 50%
axes[1,0].hist(clipped, bins=40, edgecolor='white', linewidth=0.3)
axes[1,0].axvline(np.median(clipped), color='red', linestyle='--',
                  label=f"Median: {np.median(clipped):.1f}%")
axes[1,0].set_xlabel("Relative error (%)")
axes[1,0].set_ylabel("Count")
axes[1,0].set_title("Error Distribution (clipped <50%)")
axes[1,0].legend()

# log scale predicted vs actual
axes[1,1].scatter(np.log10(y_a + 1e-10), np.log10(y_p + 1e-10), alpha=0.3, s=10)
mn_l = np.log10(y_a.min() + 1e-10)
mx_l = np.log10(y_a.max() + 1e-10)
axes[1,1].plot([mn_l, mx_l], [mn_l, mx_l], 'r--', linewidth=1.5)
axes[1,1].set_xlabel("log10(Actual)")
axes[1,1].set_ylabel("log10(Predicted)")
axes[1,1].set_title("Log Scale Accuracy")

# error vs actual value
axes[1,2].scatter(y_a, rel_error.numpy().flatten(), alpha=0.3, s=10)
axes[1,2].axhline(rel_error.median().item(), color='red', linestyle='--',
                  label=f"Median: {rel_error.median().item():.1f}%")
axes[1,2].set_xlabel("Actual deflection (m)")
axes[1,2].set_ylabel("Relative error (%)")
axes[1,2].set_title("Error vs Deflection Magnitude")
axes[1,2].set_ylim(0, 100)
axes[1,2].legend()

plt.tight_layout()
plt.savefig('surrogate_elevated_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n── New prediction vs analytical ──")

test_cases = [
    (6.0, 25000, 0.0005, 200e9, 0.5),
    (4.0, 10000, 0.0002, 195e9, 0.4),
    (8.0, 40000, 0.0008, 205e9, 0.6),
    (3.0, 5000,  0.0001, 200e9, 0.5),
]
def predict_with_uncertainty(mdl, x, n_samples=100):
    mdl.train()
    with torch.no_grad():
        preds = torch.stack([mdl(x) for _ in range(n_samples)])
    return preds.mean(dim=0), preds.std(dim=0)

u_model = model

for L_t, P_t, I_t, E_t, a_t in test_cases:
    a_m_t = a_t * L_t
    b_m_t = (1 - a_t) * L_t
    analytical = (P_t * a_m_t**2 * b_m_t**2) / (3 * E_t * I_t * L_t)

    inp      = torch.tensor([[L_t, P_t, I_t, E_t, a_t]], dtype=torch.float32)
    inp_norm = (inp - X_mean) / X_std

    # standard prediction
    with torch.no_grad():
      pred_norm = model(inp_norm)
      pred_log  = pred_norm * y_std + y_mean
      predicted = torch.exp(pred_log).item()

    error = abs(predicted - analytical) / analytical * 100
    print(f"L={L_t}m P={int(P_t)}N a={a_t} | "
          f"Analytical: {analytical:.7f}m | "
          f"Surrogate:  {predicted:.7f}m | "
          f"Error: {error:.2f}%")