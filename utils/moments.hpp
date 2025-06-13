#pragma once
#include <opencv2/opencv.hpp>
#include <cstddef>

struct RawMoments {
    double m00;
    double m01;
    double m10;
};

struct CentralMoments {
    double mu00;
    double mu02;
    double mu20;
    double mu11;
};

struct Features {
    double feature1;   // compactness: circumference^2 / (100 * area)
    double feature2;   // elongation: mu_min / mu_max
};

RawMoments calculateRawMoments(
    const cv::Mat& original,
    const cv::Mat& indexed,
    const std::size_t idx
);
double calculateCircumference(const cv::Mat& indexed, const std::size_t idx);
CentralMoments calculateCentralMoments(
    const cv::Mat& original,
    const cv::Mat& indexed,
    const std::size_t idx,
    const RawMoments& rawMoments
);
Features calculateFeatures(const CentralMoments& moments, const double circumference);

// All of the above for one object.
Features computeObjectFeatures(const cv::Mat& original, const cv::Mat& indexed, const std::size_t idx);


struct FeatureMinMax {
    double f1Min;
    double f1Max;
    double f2Min;
    double f2Max;
};

// Scales the features of all vectors to 0..1 in place; returns the original range.
template <typename ITERABLE>
FeatureMinMax scaleFeatures(ITERABLE& featureVectors) {
    FeatureMinMax range;
    range.f1Min = range.f1Max = featureVectors[0].feature1;
    range.f2Min = range.f2Max = featureVectors[0].feature2;
    for (const auto& vec : featureVectors) {
        if (vec.feature1 < range.f1Min) range.f1Min = vec.feature1;
        if (vec.feature1 > range.f1Max) range.f1Max = vec.feature1;
        if (vec.feature2 < range.f2Min) range.f2Min = vec.feature2;
        if (vec.feature2 > range.f2Max) range.f2Max = vec.feature2;
    }
    constexpr double epsilon = 1e-10;
    const double f1Range = range.f1Max - range.f1Min + epsilon;
    const double f2Range = range.f2Max - range.f2Min + epsilon;
    for (auto& vec : featureVectors) {
        vec.feature1 = (vec.feature1 - range.f1Min) / f1Range;
        vec.feature2 = (vec.feature2 - range.f2Min) / f2Range;
    }
    return range;
}

// Scales one feature vector with a range returned by scaleFeatures().
Features scaleFeatures(const Features& features, const FeatureMinMax& range);
