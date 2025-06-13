#include "image_io.hpp"
#include "display.hpp"
#include "segmentation.hpp"
#include "plot.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>


int main() {
    cv::Mat original = loadImage("train.png", cv::IMREAD_GRAYSCALE);
    const auto [indexed, count] = indexObjects(original, 40);
    std::cout << "Found " << count << " objects" << std::endl;

    std::vector<cv::Scalar> colors;
    std::vector<std::string> labels;
    for (size_t i = 1; i <= count; ++i) {
        colors.push_back(paletteColor(i - 1));
        labels.push_back(std::to_string(i));
    }
    show("Original", original);
    show("Indexed objects", labelObjects(original, indexed, colors, labels));

    // One object at a time, as in the exercise; any key moves to the next one.
    if (!noWait()) {
        for (size_t i = 1; i <= count; ++i) {
            const std::string window = "Indexed object " + std::to_string(i);
            cv::imshow(window, getIndexedObject(indexed, i) * 255);
            cv::waitKey(0);
            cv::destroyWindow(window);
        }
    }
    show("Indexed object 1", getIndexedObject(indexed, 1) * 255);
    waitForKey();
}
