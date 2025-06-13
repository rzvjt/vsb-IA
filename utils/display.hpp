#pragma once
#include <opencv2/opencv.hpp>
#include <string>

// Shows image in a window sized to the image, and saves it as
// results/<program>/<window name>.png. Float images are treated like cv::imshow
// does (0..1 range) and saved as 8-bit.
void showAndSave(const std::string& program, const std::string& window, const cv::Mat& image);

// True when the IA_NO_WAIT environment variable is set (used to regenerate
// results/ without user interaction).
bool noWait();

// Waits for a key press, like cv::waitKey(0). Returns immediately when
// noWait() is true.
void waitForKey();

#ifdef IA_PROGRAM
// IA_PROGRAM is set by CMake to the name of the executable.
inline void show(const std::string& window, const cv::Mat& image) {
	showAndSave(IA_PROGRAM, window, image);
}
#endif
