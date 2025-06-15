# Image Analysis

Image analysis exercises in C++20 with OpenCV 4, plus one PyTorch notebook. Most algorithms are written by hand on top of `cv::Mat`; OpenCV is used for loading, displaying and drawing.

## Structure

| Folder | Contents |
| --- | --- |
| [src/](src/) | One program per exercise, each with its own `main` |
| [utils/](utils/) | Code shared between programs (thresholding, indexing, moments, plotting), built as the `ia_utils` library |
| [notebooks/](notebooks/) | The PyTorch exercise |
| [images/](images/) | Input images and video used by the programs |
| [results/](results/) | Output images saved by the programs |
| `data/` | MNIST and the trained model; downloaded or created by the notebook, not in git |

## Exercises

| Exercise | Program |
| --- | --- |
| Thresholding | [`thresholding`](src/thresholding.cpp) |
| Indexing | [`indexing`](src/indexing.cpp) |
| Computing moments | [`moments`](src/moments.cpp) |
| Features from moments | [`moments`](src/moments.cpp) |
| Classification using etalons | [`etalons`](src/etalons.cpp) |
| Classification using k-means | [`kmeans`](src/kmeans.cpp) |
| Own neural network | [`neural_network`](src/neural_network.cpp) |
| Deep neural network for number classification | [`deep_neural_network.ipynb`](notebooks/deep_neural_network.ipynb) |
| Histogram of Oriented Gradients | [`hog`](src/hog.cpp) |
| Background subtraction (MOG) | [`mog`](src/mog.cpp) |

## Requirements (Fedora)

```sh
sudo dnf install gcc-c++ cmake ninja-build opencv-devel
```

`ninja-build` is optional: leave out `-G Ninja` below to use Make instead.

For the notebook, a Python virtual environment; the CPU-only PyTorch build is much smaller than the default CUDA one and plenty for LeNet:

```sh
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

## Building and running

```sh
cmake -S . -B build -G Ninja    # configure (Release by default)
cmake --build build             # build every program
./build/moments                 # run one of them
```

To build only one program: `cmake --build build --target moments`. For a debug build, configure with `-DCMAKE_BUILD_TYPE=Debug`.

Every program opens OpenCV windows; press any key in a window to exit. Every image shown is also saved, at full size, to `results/<program>/<window name>.png` (for the slider program, whenever the slider moves). The images below come from there. To regenerate them all without waiting for key presses, run each program with `IA_NO_WAIT=1` set.

The notebook is run from VS Code or Jupyter with the `.venv` kernel; it saves its plots to `results/deep_neural_network/`.

## Programs

### Thresholding

Program: [`thresholding`](src/thresholding.cpp). Binary thresholding with a `Threshold` slider; the saved image is the last slider setting, 40 by default, the value used by the later exercises (`train.png`).

| original | thresholded |
| :---: | :---: |
| ![original](results/thresholding/original.png) | ![thresholded](results/thresholding/thresholded.png) |

### Indexing

Program: [`indexing`](src/indexing.cpp). Labels the connected objects of the thresholded image by flood fill, numbered in the order they are found. The program then shows the objects one at a time.

| indexed objects | indexed object 1 |
| :---: | :---: |
| ![indexed objects](results/indexing/indexed_objects.png) | ![indexed object 1](results/indexing/indexed_object_1.png) |

### Computing moments

Program: [`moments`](src/moments.cpp). Raw moments m00, m10, m01, the centre of mass from them, and the central moments μ20, μ02, μ11 of every object; the program prints them all in a table.

| centres of mass |
| :---: |
| ![centres of mass](results/moments/centres_of_mass.png) |

### Features from moments

Program: [`moments`](src/moments.cpp). Two features per object: F1 = circumference² / (100 · area), the compactness, and F2 = μmin / μmax, the elongation, from the eigenvalues of the central moments. Squares, stars and rectangles form three separate groups.

| F1 / F2 per object | feature space |
| :---: | :---: |
| ![features](results/moments/features_f1_f2.png) | ![feature space](results/moments/feature_space.png) |

### Classification using etalons

Program: [`etalons`](src/etalons.cpp). An etalon (mean feature vector) per class from the labelled objects of `train.png`, with the features scaled to 0..1; every object of `test02.png` gets the class of the nearest etalon. Large points are the etalons, small ones the test objects.

| etalons in feature space | classified test objects |
| :---: | :---: |
| ![etalons](results/etalons/scaled_etalons_in_feature_space.png) | ![classified](results/etalons/classified_test_objects.png) |

### Classification using k-means

Program: [`kmeans`](src/kmeans.cpp). The same features, clustered into 3 clusters by k-means without labels (10 iterations, starting from one object of each shape).

| clustered objects | clusters in feature space |
| :---: | :---: |
| ![clustered objects](results/kmeans/clustered_objects.png) | ![clusters](results/kmeans/clusters_in_feature_space.png) |

### Own neural network

Program: [`neural_network`](src/neural_network.cpp). A 2-4-2 multilayer perceptron with sigmoid activations, trained by backpropagation on two classes of 2D points (inputs around 0.65 and around 0.25) until the error drops below 0.001, then tested on 100 random points. The decision map classifies every point of the input space; gray is the "uncertain" answer the network gives when the two outputs are close. The weights start random, so the boundary differs from run to run.

| decision map |
| :---: |
| ![decision map](results/neural_network/decision_map.png) |

### Deep neural network for number classification

Notebook: [`deep_neural_network.ipynb`](notebooks/deep_neural_network.ipynb). LeNet trained on MNIST for 5 epochs (validation error 1.76 %), then slid over `numbers_rgb.png` in 28×28 windows; every window classified with confidence above 0.95 is drawn with its digit.

| training loss | detected digits |
| :---: | :---: |
| ![training loss](results/deep_neural_network/training_loss.png) | ![detected digits](results/deep_neural_network/detected_digits.png) |

### Histogram of Oriented Gradients

Program: [`hog`](src/hog.cpp). Sobel gradients, 9-bin orientation histograms over 8×8 cells, then 2×2-cell blocks concatenated into 36 bins and L2-normalized (`test03.png`). The histograms are drawn as rows of bins, one row per row of cells or blocks, enlarged 3×.

| input | gradient magnitudes |
| :---: | :---: |
| ![input](results/hog/input.png) | ![gradient magnitudes](results/hog/gradient_magnitudes.png) |

| cell histograms |
| :---: |
| ![cell histograms](results/hog/cell_linear_histograms.png) |

| overlapping block histograms |
| :---: |
| ![block histograms](results/hog/overlapping_block_linear_histograms.png) |

### Background subtraction (MOG)

Program: [`mog`](src/mog.cpp). Per-pixel mixture of 3 Gaussians over the grayscale video `street.mpg`, updated every frame; pixels that do not match a likely background Gaussian are foreground. The program plays the whole video (`q` quits); the saved images are frame 300, at half size.

| frame 300 | foreground mask |
| :---: | :---: |
| ![frame](results/mog/original.png) | ![foreground mask](results/mog/foreground_mask.png) |
