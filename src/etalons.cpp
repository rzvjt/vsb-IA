#include "image_io.hpp"
#include "display.hpp"
#include "segmentation.hpp"
#include "moments.hpp"
#include "plot.hpp"
#include <opencv2/opencv.hpp>
#include <array>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using std::size_t;

constexpr size_t NUM_CLASSES = 3;
constexpr size_t NUM_OBJECTS = 12;
constexpr size_t OBJECTS_PER_CLASS = 4;

struct Etalons {
    std::array<Features, NUM_CLASSES> classVectors = {
        Features{0.0, 0.0},
        Features{0.0, 0.0},
        Features{0.0, 0.0}
    };
    std::array<std::string, NUM_CLASSES> classNames = {
        "square",
        "star",
        "rectangle"
    };
    // Class of each object of train.png, in indexing order.
    std::array<size_t, NUM_OBJECTS> objectClasses = {
        0, 0, 0, 0,
        1, 1, 1, 1,
        2, 2, 2, 2
    };
};


size_t findClosestClass(const Etalons& etalons, const Features& features) {
    double minDistance = std::numeric_limits<double>::infinity();
    size_t closestClass = 0;
    for (size_t i = 0; i < NUM_CLASSES; ++i) {
        const double f1Diff = features.feature1 - etalons.classVectors[i].feature1;
        const double f2Diff = features.feature2 - etalons.classVectors[i].feature2;
        const double eucDistSquared = f1Diff * f1Diff + f2Diff * f2Diff;
        if (eucDistSquared < minDistance) {
            minDistance = eucDistSquared;
            closestClass = i;
        }
    }
    return closestClass;
}


int main() {
    // Training: an etalon is the mean feature vector of the objects of a class.
    cv::Mat train = loadImage("train.png", cv::IMREAD_GRAYSCALE);
    const auto [indexedTrain, trainCount] = indexObjects(train, 40);
    Etalons etalons;
    for (size_t i = 1; i <= trainCount && i <= NUM_OBJECTS; ++i) {
        const Features features = computeObjectFeatures(train, indexedTrain, i);
        const size_t classIdx = etalons.objectClasses[i - 1];
        constexpr double multiplier = 1.0 / OBJECTS_PER_CLASS;
        etalons.classVectors[classIdx].feature1 += multiplier * features.feature1;
        etalons.classVectors[classIdx].feature2 += multiplier * features.feature2;
    }
    const FeatureMinMax range = scaleFeatures(etalons.classVectors);

    // Testing: every object of test02.png gets the class of the nearest etalon.
    cv::Mat test = loadImage("test02.png", cv::IMREAD_GRAYSCALE);
    const auto [indexedTest, testCount] = indexObjects(test, 40);
    std::vector<cv::Scalar> colors;
    std::vector<std::string> labels;
    std::vector<PlotPoint> points;
    for (size_t i = 1; i <= testCount; ++i) {
        const Features features = computeObjectFeatures(test, indexedTest, i);
        const Features scaledFeatures = scaleFeatures(features, range);
        const size_t closestClassIdx = findClosestClass(etalons, scaledFeatures);
        std::printf("Object %zu: predicted %s, F1: %f, F2: %f\n",
            i, etalons.classNames[closestClassIdx].c_str(), features.feature1, features.feature2);
        colors.push_back(paletteColor(closestClassIdx));
        labels.push_back(etalons.classNames[closestClassIdx]);
        points.push_back({scaledFeatures, paletteColor(closestClassIdx), ""});
    }
    for (size_t c = 0; c < NUM_CLASSES; ++c) {
        points.push_back({etalons.classVectors[c], paletteColor(c), etalons.classNames[c], true});
    }

    show("Scaled etalons in feature space", featurePlot(points));
    show("Classified test objects", labelObjects(test, indexedTest, colors, labels, 1));
    waitForKey();
}
