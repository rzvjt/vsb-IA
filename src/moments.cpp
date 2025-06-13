#include "image_io.hpp"
#include "display.hpp"
#include "segmentation.hpp"
#include "moments.hpp"
#include "plot.hpp"
#include <opencv2/opencv.hpp>
#include <cstdio>
#include <string>
#include <vector>


int main() {
    cv::Mat original = loadImage("train.png", cv::IMREAD_GRAYSCALE);
    const auto [indexed, count] = indexObjects(original, 40);

    std::printf("%3s %10s %10s %10s %8s %8s %12s %12s %12s %6s %8s %8s\n",
        "obj", "m00", "m10", "m01", "xt", "yt", "mu20", "mu02", "mu11", "circ", "F1", "F2");
    std::vector<cv::Scalar> colors;
    std::vector<std::string> centreLabels, featureLabels;
    std::vector<PlotPoint> points;
    for (size_t i = 1; i <= count; ++i) {
        const RawMoments rawMoments = calculateRawMoments(original, indexed, i);
        const double circumference = calculateCircumference(indexed, i);
        const CentralMoments moments = calculateCentralMoments(original, indexed, i, rawMoments);
        const Features features = calculateFeatures(moments, circumference);
        const double xt = rawMoments.m10 / rawMoments.m00;
        const double yt = rawMoments.m01 / rawMoments.m00;
        std::printf("%3zu %10.0f %10.0f %10.0f %8.2f %8.2f %12.0f %12.0f %12.0f %6.0f %8.4f %8.4f\n",
            i, rawMoments.m00, rawMoments.m10, rawMoments.m01, xt, yt,
            moments.mu20, moments.mu02, moments.mu11, circumference, features.feature1, features.feature2);

        char text[64];
        colors.push_back(paletteColor(i - 1));
        std::snprintf(text, sizeof(text), "%zu: (%.0f, %.0f)", i, xt, yt);
        centreLabels.push_back(text);
        std::snprintf(text, sizeof(text), "%.4f / %.2f", features.feature1, features.feature2);
        featureLabels.push_back(text);
        points.push_back({features, paletteColor(i - 1), ""});
    }

    // Computing moments: centre of mass of every object, from m10/m00 and m01/m00.
    cv::Mat centres = labelObjects(original, indexed, colors, centreLabels);
    for (size_t i = 1; i <= count; ++i) {
        const RawMoments rawMoments = calculateRawMoments(original, indexed, i);
        const cv::Point centre(3 * rawMoments.m10 / rawMoments.m00, 3 * rawMoments.m01 / rawMoments.m00);
        cv::drawMarker(centres, centre, cv::Scalar(0, 0, 0), cv::MARKER_CROSS, 10, 2);
    }
    show("Centres of mass", centres);

    // Features from moments: F1 (compactness) / F2 (elongation) of every object.
    show("Features F1 F2", labelObjects(original, indexed, colors, featureLabels));
    show("Feature space", featurePlot(points));
    waitForKey();
}
