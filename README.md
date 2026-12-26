# INFERNO Project - 8th CASSINI Hackathon

Detecting vehicles in aerial images with a neural network, and finding changes on the ground in Sentinel-2 satellite images.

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
| Automatic change detection | Tested on a public dataset of urban changes, not yet connected to the download |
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

## Change detection

`change_detection.py` compares two Sentinel-2 images of the same place and marks what changed. It is tested on [OSCD](https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection), a public dataset with 24 pairs of images in which the urban changes, mainly new buildings and roads, are marked by hand.

Two methods are compared:

- **Difference:** how much the 13 bands of each pixel changed, with a threshold. Nothing is learned.
- **Network:** a small siamese U-Net ([FC-Siam-diff](https://doi.org/10.1109/ICIP.2018.8451652)) that reads both images and compares their features. It is trained on 11 pairs, and 3 more are used to choose the best epoch and the threshold.

Results over all the pixels of the 10 test pairs (1 is perfect):

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Difference | 0.26 | 0.23 | 0.24 |
| Network | 0.36 | 0.39 | **0.37** |

![A long construction site found by both methods](plots/changes_4.png)

*The best test pair for both methods (F1 about 0.69): a long construction site is clearly visible.*

![Crop fields marked as changes by mistake](plots/changes_2.png)

*A hard test pair (F1 below 0.05): both methods mark fields that only changed color, and miss most of the small real changes.*

The network is better than the simple difference, but it is not reliable enough to use alone: about two thirds of the pixels it marks are not urban changes, and it misses about 60% of the real ones. The score also varies a lot between places, from 0.05 to 0.69. With only 14 pairs to learn from, more training data would be the first thing to try.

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

**Compare the change detection methods.** The dataset is downloaded automatically. It takes about 5 minutes on a free Google Colab GPU:

```bash
python change_detection.py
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
| `change_detection.py` | Training and test of the two change detection methods |
| `change_results.csv` | The change detection results above |
| `sentinel_ua_datacubes_extraction.py` | Sentinel-2 time series of a region |
| `DataDownload_RGB_images.py` | Sentinel-2 color image of Turin |

## Dataset licenses

**VEDAI** may only be used for research, teaching and personal experiments, not commercially: S. Razakarivony and F. Jurie, *Vehicle Detection in Aerial Imagery: A small target detection benchmark*, 2015.

**OSCD** has its own license terms, listed on its page: R. Caye Daudt, B. Le Saux, A. Boulch and Y. Gousseau, *Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks*, 2018. The images are modified Copernicus Sentinel data.
