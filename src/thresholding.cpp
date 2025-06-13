#include "image_io.hpp"
#include "display.hpp"
#include "segmentation.hpp"
#include <opencv2/opencv.hpp>
#include <string>

cv::Mat original, thresholded;


void onTrackbarChange(int, void*) {
    const uchar threshold = cv::getTrackbarPos("Threshold", "Thresholded");
    thresholded = thresholdImage(original, threshold) * 255;
    cv::setWindowTitle("Thresholded", "Thresholded (threshold: " + std::to_string(threshold) + ")");
    show("Thresholded", thresholded);
}


int main() {
    original = loadImage("train.png", cv::IMREAD_GRAYSCALE);
    show("Original", original);
    thresholded = thresholdImage(original, 40) * 255;
    show("Thresholded", thresholded);
    cv::createTrackbar("Threshold", "Thresholded", nullptr, 255, onTrackbarChange);
    cv::setTrackbarPos("Threshold", "Thresholded", 40);
    onTrackbarChange(0, nullptr);
    waitForKey();
}
