# INFERNO Project - 8th CASSINI Hackathon

Detecting vehicles in aerial images with a neural network, and following an area over time with Sentinel-2 satellite images.

INFERNO was our project for the 8th CASSINI Hackathon (Rome, November 2024), whose theme was EU space for security and defence. The code was improved in 2026.

## The idea

INFERNO aims to detect and analyze military activity by combining free and commercial satellite images, so that the expensive images are bought only where they are needed:

1. **Watch a large area.** Free Sentinel-2 images of a region are collected regularly. Our test area was the Donetsk region in Ukraine.
2. **Notice changes.** An AI model looks for changes on the ground, such as mechanized movements or modifications to known military infrastructure. Sentinel-2 pixels are 10 m wide, so single vehicles are not visible at this step.
3. **Look closer.** Where something changed, high-resolution images are requested from commercial providers such as Maxar or Airbus.
4. **Identify the vehicles.** A neural network detects the vehicles in those images and recognizes their type.

| Step | Status |
|---|---|
| Sentinel-2 image download | Implemented |
| Automatic change detection | Planned |
| Requests to commercial providers | Planned |
| Vehicle detection and classification | Implemented for civilian vehicles |
| Recognition of military vehicles | Planned, needs a dataset that includes them |

![Vehicles detected in a test image](plots/output_detection_vedai_00000277.png)

*Detections in an image that was not used for training. Image from the VEDAI dataset.*

## Vehicle detector

The detector is a Faster R-CNN (ResNet-50 FPN) pre-trained on COCO and fine-tuned on [VEDAI](https://downloads.greyc.fr/vedai/), a public dataset of aerial images. The version used here has 25 cm pixels.

| | |
|---|---|
| Images | 980 for training, 109 for validation, 121 for testing (official fold 3) |
| Classes | 9 (motorcycles and buses are left out, with only 7 examples in total) |
| Training | 20 epochs with random flips, about 1 hour on a free Google Colab GPU (T4) |
| Model used | The epoch with the best validation score (epoch 11) |

Results on the test images, as average precision at an IoU of 0.5 (1 is perfect):

| Class | Vehicles in the test images | AP50 |
|---|---|---|
| Car | 135 | 0.86 |
| Camping car | 39 | 0.85 |
| Pickup | 94 | 0.82 |
| Van | 10 | 0.81 |
| Truck | 30 | 0.76 |
| Tractor | 19 | 0.75 |
| Boat | 17 | 0.75 |
| Plane | 9 | 1.00 |
| Other | 20 | 0.50 |
| **Mean** | **373** | **0.79** |

### Limits

- **One test fold.** Planes, vans and other rare classes have few test examples, so their scores are uncertain.
- **Image scale matters.** The model expects pixels of about 25 cm, so other images should be resized to that first. On other sources it is less reliable: in [this parking lot](plots/output_detection_cars_in_parking.png) it finds most vehicles, but misses a few and mixes up some cars and pickups.
- **Double detections.** The same vehicle sometimes gets two boxes with different classes.
- **Civilian vehicles only.** VEDAI has no military vehicles.

## Sentinel-2 time series

`sentinel_ua_datacubes_extraction.py` splits a region (here the Donetsk and Luhansk regions of Ukraine) into cells of about 3 km, downloads the images of the chosen cells from the [Copernicus Data Space](https://dataspace.copernicus.eu/) with openEO, and saves a GIF of the vegetation index (NDVI) over time.

The 2026 version was tested with simulated data, not yet with a real download.

## How to run

```bash
pip install -r requirements.txt
```

**Train the detector.** Open `train_on_colab.ipynb` in Google Colab, which also downloads the dataset. Or download VEDAI (512x512 version) and run:

```bash
python training_object_detection.py --images Vehicules512 --annotations Annotations512
```

**Detect vehicles in an image**, with the trained model:

```bash
python inference_object_detection.py images_to_analyze/test_image.png
```

**Download Sentinel-2 images.** This needs a free Copernicus Data Space account:

```bash
python sentinel_ua_datacubes_extraction.py --first-cell 0 --num-cells 1
```

## Files

| File | Content |
|---|---|
| `training_object_detection.py` | Training and accuracy test |
| `inference_object_detection.py` | Detection in one image |
| `train_on_colab.ipynb` | The training on Google Colab |
| `vedai_folds.csv` | Official VEDAI test folds |
| `detection_results.csv` | The results above |
| `sentinel_ua_datacubes_extraction.py` | Sentinel-2 time series of a region |
| `DataDownload_RGB_images.py` | Sentinel-2 color image of Turin |

## Dataset license

VEDAI may only be used for research, teaching and personal experiments, not commercially: S. Razakarivony and F. Jurie, *Vehicle Detection in Aerial Imagery: A small target detection benchmark*, 2015.
