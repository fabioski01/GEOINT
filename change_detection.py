"""
Detect changes between two Sentinel-2 images of the same place, taken months or years apart.

Two methods are compared on OSCD, a public dataset with 24 pairs of images in which the
urban changes (mainly new buildings and roads) are marked by hand:
1. Difference: how much the colors of each pixel changed, with a threshold. Nothing is learned.
2. Network: a small siamese U-Net (FC-Siam-diff, Daudt et al. 2018) trained on the marked changes.
"""

import argparse
import copy
import csv
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F

# Pairs of the training set held out to choose the thresholds and the best epoch
VALIDATION_PAIRS = (2, 6, 10)
PATCH = 96


def load_pairs(split):
    """
    Load the image pairs of OSCD.

    Args:
        split (str): "train" (14 pairs) or "test" (10 pairs).

    Returns:
        list: One (before, after, mask) per pair. The images have 13 bands and are standardized,
        the mask is True where something changed.
    """
    path = hf_hub_download("blanchon/OSCD_MSI", f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    pairs = []
    for row in pq.ParquetFile(path).iter_batches(batch_size=1):
        mask = np.asarray(Image.open(io.BytesIO(row["mask"][0].as_py()["bytes"]))) > 0
        images = []
        for column in ("image1", "image2"):
            # The images are stored as nested lists: bands, rows, columns
            pixels = row[column].storage if isinstance(row[column], pa.ExtensionArray) else row[column]
            pixels = pixels.flatten().flatten().flatten().to_numpy()
            images.append(standardize(pixels.reshape(-1, *mask.shape)))
        pairs.append((*images, mask))
    return pairs


def standardize(image):
    """Give each band mean 0 and deviation 1, to reduce differences in light, season and haze."""
    image = np.asarray(image, dtype=np.float32)
    low, high = np.percentile(image, (1, 99), axis=(1, 2), keepdims=True)
    image = np.clip(image, low, high)
    image = (image - image.mean((1, 2), keepdims=True)) / (image.std((1, 2), keepdims=True) + 1e-6)
    return image.astype(np.float32)


def difference_score(before, after, sigma=2):
    """Size of the change of each pixel over all the bands, smoothed to remove isolated pixels."""
    return gaussian_filter(np.sqrt(((after - before) ** 2).mean(0)), sigma)


class SiameseUNet(nn.Module):
    """U-Net that reads both images with the same encoder and compares their features."""

    def __init__(self, bands=13, widths=(16, 32, 64, 128), dropout=0.2):
        super().__init__()

        def block(n_in, n_out):
            layers = []
            for n in (n_in, n_out):
                layers += [nn.Conv2d(n, n_out, 3, padding=1), nn.BatchNorm2d(n_out), nn.ReLU(), nn.Dropout2d(dropout)]
            return nn.Sequential(*layers)

        self.encoder = nn.ModuleList(block(a, b) for a, b in zip((bands,) + widths[:-1], widths))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(widths[:-1], widths[1:]))
        self.decoder = nn.ModuleList(block(2 * a, a) for a in widths[:-1])
        self.head = nn.Conv2d(widths[0], 1, 1)

    def encode(self, x):
        features = []
        for i, block in enumerate(self.encoder):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            features.append(x)
        return features

    def forward(self, before, after):
        differences = [torch.abs(a - b) for a, b in zip(self.encode(before), self.encode(after))]
        x = differences[-1]
        for i in reversed(range(len(self.decoder))):
            x = self.decoder[i](torch.cat([self.up[i](x), differences[i]], dim=1))
        return self.head(x)[:, 0]


def network_score(model, before, after, device):
    """Probability of change of each pixel, for a whole image."""
    height, width = before.shape[1:]
    pad = (0, -width % 8, 0, -height % 8)  # The network halves the image three times
    images = [F.pad(torch.from_numpy(x)[None].to(device), pad, mode="replicate") for x in (before, after)]
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(*images))[0, :height, :width].cpu().numpy()


def random_batch(pairs, batch_size, rng):
    """
    Cut random patches, turned and flipped at random. Half of them are centered near a change,
    because only a few percent of the pixels changed.
    """
    batch = []
    for i in range(batch_size):
        before, after, mask = pairs[rng.integers(len(pairs))]
        height, width = mask.shape
        y, x = rng.integers(height - PATCH + 1), rng.integers(width - PATCH + 1)
        if i % 2 == 0 and mask.any():
            changed = np.argwhere(mask)
            y, x = changed[rng.integers(len(changed))] - rng.integers(PATCH, size=2)
            y, x = np.clip(y, 0, height - PATCH), np.clip(x, 0, width - PATCH)
        patch = [p[..., y:y + PATCH, x:x + PATCH] for p in (before, after, mask)]
        turns, flip = rng.integers(4), rng.integers(2)
        patch = [np.rot90(p, turns, axes=(-2, -1)) for p in patch]
        batch.append([(p[..., ::-1] if flip else p).copy() for p in patch])
    return [torch.from_numpy(np.stack(p)).float() for p in zip(*batch)]


def train_network(train, validation, device, epochs, steps=100, batch_size=16, lr=1e-3, seed=0):
    """Train the network and return the epoch with the best F1 on the validation pairs, and its threshold."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SiameseUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=epochs * steps)

    best = (-1.0, 0.5, None)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for _ in range(steps):
            before, after, mask = (t.to(device) for t in random_batch(train, batch_size, rng))
            # Changed pixels count more, because they are few
            loss = F.binary_cross_entropy_with_logits(
                model(before, after), mask, pos_weight=torch.tensor(3.0, device=device)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()

        scores = [network_score(model, b, a, device) for b, a, _ in validation]
        threshold, f1 = best_threshold(scores, [m for *_, m in validation])
        print(f"Epoch {epoch + 1}/{epochs}: loss {total / steps:.4f}, validation F1 {f1:.3f}", flush=True)
        if f1 > best[0]:
            best = (f1, threshold, copy.deepcopy(model.state_dict()))

    model.load_state_dict(best[2])
    return model, best[1]


def measure(predictions, masks):
    """Precision, recall and F1 over all the pixels of all the pairs."""
    predicted = np.concatenate([p.ravel() for p in predictions])
    changed = np.concatenate([m.ravel() for m in masks])
    hits = (predicted & changed).sum()
    precision, recall = hits / max(predicted.sum(), 1), hits / max(changed.sum(), 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-9)


def best_threshold(scores, masks):
    """Threshold with the highest F1."""
    candidates = np.quantile(np.concatenate([s.ravel() for s in scores]), np.linspace(0.5, 0.999, 100))
    f1 = [measure([s > t for s in scores], masks)[2] for t in candidates]
    return float(candidates[int(np.argmax(f1))]), float(max(f1))


def plot_pair(pair, predictions, path):
    """Save the two images, the marked changes and the changes found by each method."""
    before, after, mask = pair
    panels = [("Before", before), ("After", after), ("Marked by hand", mask)] + list(predictions.items())
    height, width = mask.shape
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.2 * height / width + 0.4))
    for ax, (title, image) in zip(axes, panels):
        if image.ndim == 3:  # Red, green and blue are bands 4, 3 and 2
            ax.imshow(np.clip(image[[3, 2, 1]].transpose(1, 2, 0) / 5 + 0.4, 0, 1))
        else:
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(epochs, output_folder):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs, test = load_pairs("train"), load_pairs("test")
    train = [p for i, p in enumerate(pairs) if i not in VALIDATION_PAIRS]
    validation = [pairs[i] for i in VALIDATION_PAIRS]
    masks = [m for *_, m in test]
    print(f"{len(train)} training, {len(validation)} validation and {len(test)} test pairs. "
          f"Changed pixels in the test pairs: {np.concatenate([m.ravel() for m in masks]).mean():.1%}")

    # The thresholds are chosen without looking at the test pairs
    threshold, _ = best_threshold([difference_score(b, a) for b, a, _ in pairs], [m for *_, m in pairs])
    predictions = {"Difference": [difference_score(b, a) > threshold for b, a, _ in test]}

    model, threshold = train_network(train, validation, device, epochs)
    predictions["Network"] = [network_score(model, b, a, device) > threshold for b, a, _ in test]

    os.makedirs(output_folder, exist_ok=True)
    rows = [("method", "precision", "recall", "F1")]
    rows += [(name, *(f"{v:.3f}" for v in measure(p, masks))) for name, p in predictions.items()]
    with open("change_results.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    print("\n".join(",".join(row) for row in rows))

    for i, pair in enumerate(test):
        f1 = {name: measure([p[i]], [pair[2]])[2] for name, p in predictions.items()}
        print(f"Test pair {i}: " + ", ".join(f"{name} F1 {v:.3f}" for name, v in f1.items()))
        plot_pair(pair, {name: p[i] for name, p in predictions.items()}, os.path.join(output_folder, f"changes_{i}.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two change detection methods on OSCD.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output", default="plots")
    args = parser.parse_args()

    main(args.epochs, args.output)
