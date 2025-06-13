#pragma once
#include "moments.hpp"
#include <opencv2/opencv.hpp>
#include <cstddef>
#include <string>
#include <vector>

// Distinct BGR color number i (cycles after a few).
cv::Scalar paletteColor(std::size_t i);

// Geometric centre of the object with index idx.
cv::Point2d objectCentroid(const cv::Mat& indexed, const std::size_t idx);

// Enlarges a grayscale image by scale and paints each object (indices
// 1..colors.size()) in its color, with its label written next to it.
cv::Mat labelObjects(
    const cv::Mat& gray,
    const cv::Mat& indexed,
    const std::vector<cv::Scalar>& colors,
    const std::vector<std::string>& labels,
    const int scale = 3
);

struct PlotPoint {
    Features position;
    cv::Scalar color;
    std::string label;
    bool large = false;    // drawn as a bigger, outlined marker
};

// Scatter plot of points in the 2D feature space (F1 on x, F2 on y), with the
// axes fitted to the points.
cv::Mat featurePlot(const std::vector<PlotPoint>& points, const int size = 400);
