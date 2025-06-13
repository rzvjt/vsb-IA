#include "display.hpp"
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <set>

#ifndef IA_RESULTS_DIR
#define IA_RESULTS_DIR "results"
#endif

static std::string toFileName(const std::string& window) {
	std::string name;
	for (unsigned char c : window) {
		if (std::isalnum(c)) {
			name += static_cast<char>(std::tolower(c));
		} else if (!name.empty() && name.back() != '_') {
			name += '_';
		}
	}
	while (!name.empty() && name.back() == '_') {
		name.pop_back();
	}
	return name.empty() ? "image" : name;
}

static cv::Mat toSavable(const cv::Mat& image) {
	if (image.depth() == CV_32F || image.depth() == CV_64F) {
		cv::Mat converted;
		image.convertTo(converted, CV_8U, 255.0);
		return converted;
	}
	return image;
}

void showAndSave(const std::string& program, const std::string& window, const cv::Mat& image) {
	static std::set<std::string> createdWindows;
	if (createdWindows.insert(window).second) {
		cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
		cv::resizeWindow(window, image.cols, image.rows);
	}
	cv::imshow(window, image);

	const std::filesystem::path dir = std::filesystem::path(IA_RESULTS_DIR) / program;
	std::filesystem::create_directories(dir);
	const std::filesystem::path file = dir / (toFileName(window) + ".png");
	if (!cv::imwrite(file.string(), toSavable(image))) {
		std::cerr << "Failed to save " << file << std::endl;
	}
}

bool noWait() {
	return std::getenv("IA_NO_WAIT") != nullptr;
}

void waitForKey() {
	if (!noWait()) {
		cv::waitKey(0);
	}
}
