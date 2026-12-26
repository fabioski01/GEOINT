import argparse
import csv
import os
import random

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from torchvision.transforms import functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image

# VEDAI class ids mapped to the consecutive labels the network needs (0 is background).
# Motorcycles (id 7) and buses (id 8) are left out: the whole dataset has only 4 and 3 of them.
CLASS_NAMES = {
    1: "car", 2: "truck", 4: "tractor", 5: "camping car", 9: "van",
    10: "other", 11: "pickup", 23: "boat", 31: "plane",
}
CLASS_TO_LABEL = {class_id: i + 1 for i, class_id in enumerate(CLASS_NAMES)}
LABEL_NAMES = {CLASS_TO_LABEL[class_id]: name for class_id, name in CLASS_NAMES.items()}


def split_images(folds_file, fold, val_fraction=0.1, seed=0):
    """
    Split the images with the official VEDAI folds.

    Args:
        folds_file (str): CSV with the fold in which each image is used for testing.
        fold (int): Test fold (1 to 10). The other nine are used for training and validation.
        val_fraction (float): Share of the remaining images held out to choose the best epoch.
        seed (int): Seed of the validation split.

    Returns:
        tuple: Lists of image names for training, validation and testing.
    """
    with open(folds_file, newline="") as f:
        rows = list(csv.DictReader(f))
    test = [row["image"] for row in rows if int(row["test_fold"]) == fold]
    rest = [row["image"] for row in rows if int(row["test_fold"]) != fold]
    random.Random(seed).shuffle(rest)
    n_val = round(len(rest) * val_fraction)
    return sorted(rest[n_val:]), sorted(rest[:n_val]), test


class VehicleDataset(torch.utils.data.Dataset):
    def __init__(self, images_dir, annotations_dir, image_names, augment=False):
        """
        Initialize the VehicleDataset.

        Args:
            images_dir (str): Path to the directory containing images.
            annotations_dir (str): Path to the directory containing annotation files.
            image_names (list): Names of the images to use, without "_co.png".
            augment (bool): Randomly flip the images, for training.
        """
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.augment = augment

        # Only the color images are used (the dataset also has infrared ones)
        self.image_bases = image_names

    def __len__(self):
        return len(self.image_bases)

    def __getitem__(self, idx):
        """
        Get a single data sample (image and its corresponding annotations).

        Args:
            idx (int): Index of the image to load.

        Returns:
            tuple: Image tensor and corresponding annotations.
        """
        base_name = self.image_bases[idx]

        # Load the color image
        color_image_path = os.path.join(self.images_dir, f"{base_name}_co.png")
        image = Image.open(color_image_path).convert("RGB")

        # Load the corresponding annotation file
        annotation_path = os.path.join(self.annotations_dir, f"{base_name}.txt")
        boxes, labels = self.parse_annotation(annotation_path)

        image = F.to_tensor(image)
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)

        # Seen from above, a flipped image is as valid as the original
        if self.augment:
            _, height, width = image.shape
            if random.random() < 0.5:
                image = image.flip(2)
                boxes = torch.stack([width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], dim=1)
            if random.random() < 0.5:
                image = image.flip(1)
                boxes = torch.stack([boxes[:, 0], height - boxes[:, 3], boxes[:, 2], height - boxes[:, 1]], dim=1)

        # Create target dictionary
        target = {
            "boxes": boxes,
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return image, target

    def parse_annotation(self, annotation_path):
        """
        Parse the annotation file to extract bounding boxes and labels.

        Each line describes one vehicle:
        290.348971  504.611640  3.012318     2         1                       0          277 303 304 279   502 498 508 511
        center x    center y    orientation  class id  fully inside the image  occluded   4 corners x       4 corners y

        Args:
            annotation_path (str): Path to the annotation file.

        Returns:
            tuple: List of bounding boxes and corresponding labels.
        """
        boxes = []
        labels = []
        with open(annotation_path, 'r') as f:
            for line in f:
                parts = list(map(float, line.split()))
                class_id = int(parts[3])
                if class_id not in CLASS_TO_LABEL:
                    continue

                # Extract corner coordinates
                corner_topleft_x, corner_topright_x, corner_bottomright_x, corner_bottomleft_x = parts[6:10]
                corner_topleft_y, corner_topright_y, corner_bottomright_y, corner_bottomleft_y = parts[10:14]

                # Compute bounding box
                x_min = min(corner_topleft_x, corner_topright_x, corner_bottomright_x, corner_bottomleft_x)
                y_min = min(corner_topleft_y, corner_topright_y, corner_bottomright_y, corner_bottomleft_y)
                x_max = max(corner_topleft_x, corner_topright_x, corner_bottomright_x, corner_bottomleft_x)
                y_max = max(corner_topleft_y, corner_topright_y, corner_bottomright_y, corner_bottomleft_y)

                # Validate bounding box dimensions
                if x_max > x_min and y_max > y_min:
                    boxes.append([x_min, y_min, x_max, y_max])
                    labels.append(CLASS_TO_LABEL[class_id])
                else:
                    print(f"Invalid box found: {[x_min, y_min, x_max, y_max]}. Skipping...")

        return boxes, labels


def get_model(num_classes, pretrained=True):
    """
    Load a pre-trained Faster R-CNN model and replace the classifier head.

    Args:
        num_classes (int): Number of classes (including background).
        pretrained (bool): Start from the COCO weights. Not needed to load a trained model.

    Returns:
        torch.nn.Module: The modified Faster R-CNN model.
    """
    print(f"Loading model with {num_classes} classes...")
    # Vehicles are only 10 to 40 pixels long, so the 512x512 images are enlarged to 1024x1024
    model = fasterrcnn_resnet50_fpn(
        weights="DEFAULT" if pretrained else None, weights_backbone=None, min_size=1024, max_size=1024
    )

    # Replace the classifier head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def collate(batch):
    """Group images and targets in tuples, because each image has a different number of vehicles."""
    return tuple(zip(*batch))


def evaluate(model, dataloader, device):
    """
    Measure the average precision (AP) at an IoU of 0.5.

    Args:
        model (torch.nn.Module): Trained model.
        dataloader (DataLoader): Images the model was not trained on.
        device (torch.device): Device (CPU/GPU).

    Returns:
        tuple: Mean AP over the classes, and a dictionary with the AP of each class.
    """
    metric = MeanAveragePrecision(iou_thresholds=[0.5], class_metrics=True)
    model.eval()
    with torch.no_grad():
        for images, targets in dataloader:
            predictions = model([img.to(device) for img in images])
            metric.update([{k: v.cpu() for k, v in p.items()} for p in predictions], list(targets))
    result = metric.compute()
    labels, values = result["classes"].reshape(-1).tolist(), result["map_per_class"].reshape(-1).tolist()
    # A class with no vehicle in these images has no AP (torchmetrics returns -1)
    per_class = {LABEL_NAMES[label]: value for label, value in zip(labels, values) if value >= 0}
    return sum(per_class.values()) / max(len(per_class), 1), per_class


def train_model(images_dir, annotations_dir, output_model_path, folds_file="vedai_folds.csv", fold=3,
                num_epochs=20, batch_size=4, lr=0.005, num_workers=2, max_images=None):
    """
    Train the Faster R-CNN model, keep the best epoch on the validation images and test it.

    A checkpoint is saved after every epoch, so running the script again continues a stopped training.

    Args:
        images_dir (str): Path to the directory containing images.
        annotations_dir (str): Path to the directory containing annotations.
        output_model_path (str): Path to save the trained model.
        folds_file (str): CSV with the official VEDAI folds.
        fold (int): Fold used for testing.
        num_epochs (int): Number of training epochs.
        batch_size (int): Batch size for training.
        lr (float): Learning rate.
        num_workers (int): Processes that load the images.
        max_images (int, optional): Use only this many images per split, for a quick trial.
    """
    train_names, val_names, test_names = split_images(folds_file, fold)
    if max_images:
        train_names, val_names, test_names = (n[:max_images] for n in (train_names, val_names, test_names))
    print(f"{len(train_names)} training, {len(val_names)} validation and {len(test_names)} test images.")

    def loader(names, training=False):
        dataset = VehicleDataset(images_dir, annotations_dir, names, augment=training)
        return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=num_workers, collate_fn=collate)

    train_loader, val_loader, test_loader = loader(train_names, training=True), loader(val_names), loader(test_names)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    checkpoint_path = output_model_path + ".checkpoint"
    resume = os.path.exists(checkpoint_path)
    model = get_model(len(CLASS_NAMES) + 1, pretrained=not resume).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(num_epochs * 0.6), int(num_epochs * 0.85)], gamma=0.1
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    first_epoch, best_map = 0, -1.0
    if resume:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        first_epoch, best_map = checkpoint["epoch"], checkpoint["best_map"]
        print(f"Continuing after epoch {first_epoch}.")

    for epoch in range(first_epoch, num_epochs):
        model.train()
        running_loss = 0.0

        for step, (images, targets) in enumerate(train_loader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Increase the learning rate gradually at the very start, or the training can diverge
            if epoch == 0:
                for group in optimizer.param_groups:
                    group["lr"] = lr * min(1.0, (step + 1) / 200)

            # Forward pass
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                losses = sum(model(images, targets).values())

            # Backward pass
            optimizer.zero_grad()
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += losses.item()

        if epoch == 0:
            for group in optimizer.param_groups:
                group["lr"] = lr
        scheduler.step()

        val_map, _ = evaluate(model, val_loader, device)
        print(f"Epoch {epoch + 1}/{num_epochs}: loss {running_loss / len(train_loader):.4f}, validation mAP {val_map:.3f}",
              flush=True)
        if val_map > best_map:
            best_map = val_map
            torch.save(model.state_dict(), output_model_path)

        # Written to a second file first, so an interruption cannot leave a broken checkpoint
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch + 1, "best_map": best_map,
        }, checkpoint_path + ".tmp")
        os.replace(checkpoint_path + ".tmp", checkpoint_path)

    # The test images are used only here, once, with the best model
    model.load_state_dict(torch.load(output_model_path, map_location=device, weights_only=True))
    test_map, per_class = evaluate(model, test_loader, device)
    counts = dict.fromkeys(LABEL_NAMES.values(), 0)
    for name in test_names:
        for label in test_loader.dataset.parse_annotation(os.path.join(annotations_dir, f"{name}.txt"))[1]:
            counts[LABEL_NAMES[label]] += 1

    lines = ["class,test_vehicles,AP50"]
    lines += [f"{name},{counts[name]},{ap:.3f}" for name, ap in per_class.items()]
    lines.append(f"mean,{sum(counts.values())},{test_map:.3f}")
    results = "\n".join(lines)
    print(f"Test results (fold {fold}):\n{results}")
    with open(os.path.splitext(output_model_path)[0] + "_results.csv", "w") as f:
        f.write(results + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the vehicle detector on VEDAI.")
    parser.add_argument("--images", default="Vehicules512")
    parser.add_argument("--annotations", default="Annotations512")
    parser.add_argument("--output", default="fasterrcnn_vehicle_detector.pth")
    parser.add_argument("--fold", type=int, default=3, help="official VEDAI fold used for testing (1 to 10)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-images", type=int, help="images per split, for a quick trial")
    args = parser.parse_args()

    train_model(args.images, args.annotations, args.output, fold=args.fold, num_epochs=args.epochs,
                batch_size=args.batch_size, max_images=args.max_images)
