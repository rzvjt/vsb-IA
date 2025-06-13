#include "image_io.hpp"
#include "display.hpp"
#include "segmentation.hpp"
#include "moments.hpp"
#include "plot.hpp"
#include <opencv2/opencv.hpp>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using std::size_t;


std::vector<size_t> computeKmeans(
        const std::vector<Features>& featureVecs,
        std::vector<Features>& centroids,
        const size_t iterations) {
    const size_t numClusters = centroids.size();
    std::vector<size_t> labels(featureVecs.size());
    for (size_t iter = 0; iter < iterations; ++iter) {
        for (size_t i = 0; i < featureVecs.size(); ++i) {
            double minDist = std::numeric_limits<double>::infinity();
            size_t bestCluster = 0;
            for (size_t k = 0; k < numClusters; ++k) {
                const double diffX = featureVecs[i].feature1 - centroids[k].feature1;
                const double diffY = featureVecs[i].feature2 - centroids[k].feature2;
                const double dist = diffX * diffX + diffY * diffY;
                if (dist < minDist) {
                    minDist = dist;
                    bestCluster = k;
                }
            }
            labels[i] = bestCluster;
        }
        std::vector<double> sumF1(numClusters, 0.0);
        std::vector<double> sumF2(numClusters, 0.0);
        std::vector<size_t> count(numClusters, 0);
        for (size_t i = 0; i < featureVecs.size(); ++i) {
            size_t cluster = labels[i];
            sumF1[cluster] += featureVecs[i].feature1;
            sumF2[cluster] += featureVecs[i].feature2;
            count[cluster]++;
        }
        for (size_t k = 0; k < numClusters; ++k) {
            if (count[k] > 0) {
                centroids[k].feature1 = sumF1[k] / count[k];
                centroids[k].feature2 = sumF2[k] / count[k];
            }
        }
    }
    return labels;
}


int main() {
    cv::Mat original = loadImage("train.png", cv::IMREAD_GRAYSCALE);
    const auto [indexed, count] = indexObjects(original, 40);
    std::vector<Features> featureVecs;
    for (size_t i = 1; i <= count; ++i) {
        featureVecs.push_back(computeObjectFeatures(original, indexed, i));
    }
    scaleFeatures(featureVecs);
    std::vector<Features> centroids = {featureVecs[8], featureVecs[4], featureVecs[0]};
    std::vector<size_t> labels = computeKmeans(featureVecs, centroids, 10);

    std::vector<cv::Scalar> colors;
    std::vector<std::string> texts;
    std::vector<PlotPoint> points;
    for (size_t i = 1; i <= count; ++i) {
        const Features& features = featureVecs[i - 1];
        std::printf("Object %zu: cluster %zu, F1: %f, F2: %f\n",
            i, labels[i - 1], features.feature1, features.feature2);
        colors.push_back(paletteColor(labels[i - 1]));
        texts.push_back("cluster " + std::to_string(labels[i - 1]));
        points.push_back({features, paletteColor(labels[i - 1]), ""});
    }
    for (size_t k = 0; k < centroids.size(); ++k) {
        points.push_back({centroids[k], paletteColor(k), "centroid " + std::to_string(k), true});
    }
    show("Clustered objects", labelObjects(original, indexed, colors, texts));
    show("Clusters in feature space", featurePlot(points));
    waitForKey();
}
