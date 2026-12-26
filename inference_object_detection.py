"""
This script demonstrates the use of a Faster R-CNN model for object detection on images.
It loads the model trained by training_object_detection.py, runs it on one image,
and saves the image with bounding boxes and class labels in the plots folder.
"""

import argparse
import os

import torch
from torchvision.transforms import functional as F
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from training_object_detection import LABEL_NAMES, get_model

def load_model(model_path, num_classes):
    """
    Load a Faster R-CNN model with saved weights.

    Args:
        model_path (str): Path to the file with the model weights.
        num_classes (int): Number of classes, including background.

    Returns:
        torch.nn.Module: Loaded model.
    """
    print(f"Loading the model from {model_path}...")
    model = get_model(num_classes, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()  # Set the model to evaluation mode
    print("Model loaded and ready for inference.")
    return model

def predict(model, image_path, device):
    """
    Perform inference on a single image.

    Args:
        model (torch.nn.Module): Trained model.
        image_path (str): Path to the image.
        device (torch.device): Device (CPU/GPU) for inference.

    Returns:
        list[dict]: Model predictions (e.g., bounding boxes, classes, scores).
    """
    print(f"Loading image from {image_path}...")
    image = Image.open(image_path).convert("RGB")

    # Preprocessing
    image_tensor = F.to_tensor(image).unsqueeze(0).to(device)

    # Enlarge the image twice, like the training images, whatever its size
    model.transform.min_size = (2 * min(image.size),)
    model.transform.max_size = 2 * max(image.size)

    # Inference
    print("Performing inference...")
    with torch.no_grad():
        predictions = model(image_tensor)

    return predictions[0]  # Return results for the single image

def plot_image_with_boxes(image, image_filename, boxes, labels, scores, class_names, threshold=0.5):
    """
    Plot an image with bounding boxes.

    Args:
        image (PIL.Image.Image): The image to display.
        image_filename (str): Filename of the image being analyzed.
        boxes (Tensor): Bounding boxes.
        labels (Tensor): Class labels.
        scores (Tensor): Prediction confidence scores.
        class_names (dict): Mapping of class ID to class name.
        threshold (float): Threshold to display boxes.
    """
    # Convert PIL image to NumPy array for Matplotlib
    if isinstance(image, Image.Image):
        image = np.array(image)

    # Plot the image
    fig, ax = plt.subplots(1, figsize=(10, 10))
    ax.imshow(image)

    # Handle 0-dimensional tensors as single elements
    if boxes.dim() == 0:
        boxes = boxes.unsqueeze(0)
        labels = labels.unsqueeze(0)
        scores = scores.unsqueeze(0)

    # Ensure tensors are at least 1D for iteration
    if boxes.dim() == 1:
        boxes = boxes.unsqueeze(0)
        labels = labels.unsqueeze(0)
        scores = scores.unsqueeze(0)

    # Filter predictions based on the threshold
    for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        # Convert the score from 0-dimensional tensor to float if needed
        if isinstance(score, torch.Tensor) and score.dim() == 0:
            score = score.item()

        if score >= threshold:
            xmin, ymin, xmax, ymax = box

            # Draw the rectangle
            rect = plt.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                edgecolor='red', facecolor='none', linewidth=2
            )
            ax.add_patch(rect)

            # Add label and score
            class_name = class_names.get(label.item(), str(label.item()))
            ax.text(
                xmin, ymin - 5, f'{class_name}: {score:.2f}',
                color='red', fontsize=9, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1),
                clip_on=True
            )

    plt.axis("off")
    plt.savefig(f'plots/output_detection_{image_filename}', bbox_inches='tight', pad_inches=0)  # Save the plot as a file
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect vehicles in an aerial image.")
    parser.add_argument("image", nargs="?", default="images_to_analyze/test_image.png")
    parser.add_argument("--model", default="fasterrcnn_vehicle_detector.pth")
    parser.add_argument("--threshold", type=float, default=0.5, help="lowest score to draw")
    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = load_model(args.model, len(LABEL_NAMES) + 1)
    model.to(device)

    # Perform inference on an image
    predictions = {k: v.cpu() for k, v in predict(model, args.image, device).items()}

    # Print the results
    print("Inference results:")
    for box, label, score in zip(predictions["boxes"], predictions["labels"], predictions["scores"]):
        if score >= args.threshold:
            print(f"{LABEL_NAMES[label.item()]}: score {score:.2f}, box {[round(v) for v in box.tolist()]}")

    # Visualize predictions
    os.makedirs("plots", exist_ok=True)
    plot_image_with_boxes(
        Image.open(args.image).convert("RGB"), os.path.basename(args.image), predictions["boxes"],
        predictions["labels"], predictions["scores"], class_names=LABEL_NAMES, threshold=args.threshold
    )
