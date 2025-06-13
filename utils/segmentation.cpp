#include "segmentation.hpp"

using std::size_t;


cv::Mat thresholdImage(const cv::Mat& input, const uchar threshold) {
    cv::Mat output = cv::Mat::zeros(input.rows, input.cols, CV_8U);
    for (size_t i = 0; i < input.rows; ++i) {
        for (size_t j = 0; j < input.cols; ++j) {
            output.at<uchar>(i, j) = input.at<uchar>(i, j) >= threshold;
        }
    }
    return output;
}


static void floodFill(cv::Mat& output, cv::Mat& thresholded, const size_t y, const size_t x, const size_t idx) {
    if (!thresholded.at<uchar>(y, x)) return;
    output.at<double>(y, x) = static_cast<double>(idx);
    thresholded.at<uchar>(y, x) = 0;
    if (y > 0) floodFill(output, thresholded, y - 1, x, idx);
    if (x > 0) floodFill(output, thresholded, y, x - 1, idx);
    if (y + 1 < output.rows) floodFill(output, thresholded, y + 1, x, idx);
    if (x + 1 < output.cols) floodFill(output, thresholded, y, x + 1, idx);
}


bool indexObject(cv::Mat& output, cv::Mat& thresholded, const size_t idx) {
    for (size_t i = 0; i < thresholded.rows; ++i) {
        for (size_t j = 0; j < thresholded.cols; ++j) {
            if (thresholded.at<uchar>(i, j)) {
                floodFill(output, thresholded, i, j, idx);
                return true;
            }
        }
    }
    return false;
}


cv::Mat getIndexedObject(const cv::Mat& indexed, const size_t idx) {
    cv::Mat output = cv::Mat::zeros(indexed.rows, indexed.cols, CV_8U);
    for (size_t i = 0; i < indexed.rows; ++i) {
        for (size_t j = 0; j < indexed.cols; ++j) {
            output.at<uchar>(i, j) = indexed.at<double>(i, j) == static_cast<double>(idx);
        }
    }
    return output;
}


IndexedImage indexObjects(const cv::Mat& gray, const uchar threshold) {
    cv::Mat thresholded = thresholdImage(gray, threshold);
    IndexedImage result{cv::Mat::zeros(gray.rows, gray.cols, CV_64F), 0};
    while (indexObject(result.indexed, thresholded, result.count + 1)) {
        ++result.count;
    }
    return result;
}
