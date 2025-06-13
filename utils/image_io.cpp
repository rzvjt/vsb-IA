#include "image_io.hpp"
#include <cstdlib>
#include <iostream>

#ifndef IA_IMAGES_DIR
#define IA_IMAGES_DIR "images"
#endif

std::string imagePath(const std::string& name) {
	return std::string(IA_IMAGES_DIR) + "/" + name;
}

cv::Mat loadImage(const std::string& name, int flags) {
	const std::string path = imagePath(name);
	cv::Mat image = cv::imread(path, flags);
	if (image.empty()) {
		std::cerr << "Failed to load image: " << path << std::endl;
		std::exit(EXIT_FAILURE);
	}
	return image;
}
