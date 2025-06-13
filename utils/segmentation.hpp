#pragma once
#include <opencv2/opencv.hpp>
#include <cstddef>

// Binary image (0/1, CV_8U): 1 where input >= threshold.
cv::Mat thresholdImage(const cv::Mat& input, const uchar threshold);

// Flood fills the first remaining object of thresholded into output (CV_64F)
// with value idx, clearing it from thresholded. Returns false if none is left.
bool indexObject(cv::Mat& output, cv::Mat& thresholded, const std::size_t idx);

// Binary mask (0/1, CV_8U) of the object with index idx.
cv::Mat getIndexedObject(const cv::Mat& indexed, const std::size_t idx);

struct IndexedImage {
	cv::Mat indexed;          // CV_64F, 0 = background, 1..count = objects
	std::size_t count;
};

// Thresholds the image and indexes all its objects, numbered 1..count in
// row-major order of their first pixel.
IndexedImage indexObjects(const cv::Mat& gray, const uchar threshold);
