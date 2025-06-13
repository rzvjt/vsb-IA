#include "moments.hpp"
#include <cmath>

using std::size_t;


RawMoments calculateRawMoments(
        const cv::Mat& original,
        const cv::Mat& indexed,
        const size_t idx) {
    RawMoments rawMoments = {0.0, 0.0, 0.0};
    for (size_t y = 0; y < indexed.rows; ++y) {
        for (size_t x = 0; x < indexed.cols; ++x) {
            if (indexed.at<double>(y, x) == static_cast<double>(idx)) {
                const double pxVal = original.at<uchar>(y, x);
                rawMoments.m00 += static_cast<double>(pxVal);
                rawMoments.m10 += static_cast<double>(x * pxVal);
                rawMoments.m01 += static_cast<double>(y * pxVal);
            }
        }
    }
    return rawMoments;
}


double calculateCircumference(const cv::Mat& indexed, const size_t idx) {
    double circumference = 0.0;
    for (size_t y = 0; y < indexed.rows; ++y) {
        for (size_t x = 0; x < indexed.cols; ++x) {
            const double dIdx = static_cast<double>(idx);
            if (indexed.at<double>(y, x) == dIdx && (
                    y == 0 || indexed.at<double>(y - 1, x) != dIdx
                    || x == 0 || indexed.at<double>(y, x - 1) != dIdx
                    || y + 1 == indexed.rows || indexed.at<double>(y + 1, x) != dIdx
                    || x + 1 == indexed.cols || indexed.at<double>(y, x + 1) != dIdx)) {
                circumference += 1.0;
            }
        }
    }
    return circumference;
}


CentralMoments calculateCentralMoments(
        const cv::Mat& original,
        const cv::Mat& indexed,
        const size_t idx,
        const RawMoments& rawMoments) {
    const double yt = rawMoments.m01 / rawMoments.m00;
    const double xt = rawMoments.m10 / rawMoments.m00;
    CentralMoments centralMoments = {0.0, 0.0, 0.0, 0.0};
    for (size_t y = 0; y < indexed.rows; ++y) {
        for (size_t x = 0; x < indexed.cols; ++x) {
            if (indexed.at<double>(y, x) == static_cast<double>(idx)) {
                const uchar pxVal = original.at<uchar>(y, x);
                const double ySubYt = y - yt;
                const double xSubXt = x - xt;
                centralMoments.mu00 += static_cast<double>(pxVal);
                centralMoments.mu02 += ySubYt * ySubYt * pxVal;
                centralMoments.mu20 += xSubXt * xSubXt * pxVal;
                centralMoments.mu11 += xSubXt * ySubYt * pxVal;
            }
        }
    }
    return centralMoments;
}


Features calculateFeatures(const CentralMoments& moments, const double circumference) {
    constexpr double epsilon = 1e-10;
    const double f2covPart = 4 * moments.mu11 * moments.mu11;
    double f2squaredPart = moments.mu20 - moments.mu02;
    f2squaredPart = f2squaredPart * f2squaredPart;
    const double f2delta = std::sqrt(f2covPart + f2squaredPart);
    const double f2muMax = (moments.mu20 + moments.mu02 + f2delta) / 2;
    const double f2muMin = (moments.mu20 + moments.mu02 - f2delta) / 2;
    return {
        .feature1 = (circumference * circumference) / (100 * moments.mu00),
        .feature2 = f2muMin / (f2muMax + epsilon)
    };
}


Features computeObjectFeatures(const cv::Mat& original, const cv::Mat& indexed, const size_t idx) {
    const RawMoments rawMoments = calculateRawMoments(original, indexed, idx);
    const double circumference = calculateCircumference(indexed, idx);
    const CentralMoments moments = calculateCentralMoments(original, indexed, idx, rawMoments);
    return calculateFeatures(moments, circumference);
}


Features scaleFeatures(const Features& features, const FeatureMinMax& range) {
    constexpr double epsilon = 1e-10;
    const double f1Range = range.f1Max - range.f1Min + epsilon;
    const double f2Range = range.f2Max - range.f2Min + epsilon;
    return Features{
        (features.feature1 - range.f1Min) / f1Range,
        (features.feature2 - range.f2Min) / f2Range
    };
}
