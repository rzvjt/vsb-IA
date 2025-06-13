#pragma once
#include <opencv2/opencv.hpp>
#include <string>

// Absolute path of a file in the project's images/ folder.
std::string imagePath(const std::string& name);

// Loads images/<name>; exits with an error message if the file cannot be read.
cv::Mat loadImage(const std::string& name, int flags = cv::IMREAD_COLOR);
