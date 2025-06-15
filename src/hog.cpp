#include "image_io.hpp"
#include "display.hpp"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using std::size_t;

template <size_t SIZE>
using Histograms = std::vector<std::vector<std::array<double, SIZE>>>;



std::pair<cv::Mat, cv::Mat> calculateGradients(const cv::Mat& image) {
	static cv::Matx<double, 3, 3> sobelX = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
	static cv::Matx<double, 3, 3> sobelY = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
	cv::Mat gradientMags = cv::Mat::zeros(image.rows, image.cols, CV_64F);
	cv::Mat gradientDirs = cv::Mat::zeros(image.rows, image.cols, CV_64F);
	for (uint y = 1; y < image.rows - 1; ++y) {
		for (uint x = 1; x < image.cols - 1; ++x) {
			double gX = 0.0;
			double gY = 0.0;
			for (uint i = 0; i < 3; i++) {
				for (uint j = 0; j < 3; j++) {
					gX += sobelX(i, j) * image.at<double>(y - 1 + i, x - 1 + j);
					gY += sobelY(i, j) * image.at<double>(y - 1 + i, x - 1 + j);
				}
			}
			gradientMags.at<double>(y, x) = std::sqrt(gX * gX + gY * gY);
            double angle = std::atan2(gY, gX) * 180.0 / CV_PI;
            if (angle < 0) angle += 180.0;
            gradientDirs.at<double>(y, x) = angle;
		}
	}
	return {gradientMags, gradientDirs};
}


Histograms<9> calculateCellHistograms(
        const cv::Mat& gradientMags,
        const cv::Mat& gradientDirs,
        const size_t cellSize) {
    const size_t cellsY = gradientMags.rows / cellSize;
    const size_t cellsX = gradientMags.cols / cellSize;
    Histograms<9> histograms(cellsY, std::vector<std::array<double, 9>>(cellsX));
    for (uint y = 0; y < cellsY; ++y) {
		for (uint x = 0; x < cellsX; ++x) {
            histograms[y][x] = std::array<double, 9>{};
            for (size_t i = 0; i < cellSize; ++i) {
                for (size_t j = 0; j < cellSize; ++j) {
                    size_t pxY = y * cellSize + i;
                    size_t pxX = x * cellSize + j;
                    const double angle = gradientDirs.at<double>(pxY, pxX);
                    const double magnitude = gradientMags.at<double>(pxY, pxX);
                    size_t bin = std::min<size_t>(static_cast<size_t>(angle / 20.0), 8);
                    histograms[y][x][bin] += magnitude;
                }    
            }
        }
    }
    return histograms;
}


Histograms<36> normalizeCellHistograms(const Histograms<9>& histograms) {
    constexpr double epsilon = 1e-9;
    const size_t cellsY = histograms.size();
    const size_t cellsX = histograms[0].size();
    Histograms<36> normalizedHistograms(cellsY - 1, std::vector<std::array<double, 36>>(cellsX - 1));
    for (uint y = 0; y < cellsY - 1; ++y) {
		for (uint x = 0; x < cellsX - 1; ++x) {
            for (size_t i = 0; i < 9; ++i) {
                normalizedHistograms[y][x][i] = histograms[y][x][i];
                normalizedHistograms[y][x][9 + i] = histograms[y][x + 1][i];
                normalizedHistograms[y][x][18 + i] = histograms[y + 1][x][i];
                normalizedHistograms[y][x][27 + i] = histograms[y + 1][x + 1][i];
            }
            double sumSq = 0.0;
            for (const double value : normalizedHistograms[y][x]) {
                sumSq += value * value;
            }
            const double normFactor = std::sqrt(sumSq + epsilon);
            for (double& value : normalizedHistograms[y][x]) {
                value /= normFactor;
            }
        }
    }
    return normalizedHistograms;
}


template <size_t BINS>
cv::Mat visualizeLinearHistograms(const Histograms<BINS>& histograms, const size_t scale = 3) {
    const int cellsY = histograms.size();
    const int cellsX = histograms[0].size();
    cv::Mat vis(cellsY, cellsX * BINS, CV_64F);
    for (int y = 0; y < cellsY; ++y) {
        for (int x = 0; x < cellsX; ++x) {
            for (int b = 0; b < BINS; ++b) {
                vis.at<double>(y, x * BINS + b) = histograms[y][x][b];
            }
        }
    }
    constexpr double epsilon = 1e-9;
    double minVal, maxVal;
    cv::minMaxLoc(vis, &minVal, &maxVal);
    vis.convertTo(vis, CV_8U, 255.0 / (maxVal - minVal + epsilon));
    cv::Mat visResized;
    cv::resize(vis, visResized, cv::Size(), scale, scale, cv::INTER_NEAREST);
    return visResized;
}


int main() {
    cv::Mat image = loadImage("test03.png", cv::IMREAD_GRAYSCALE);
    show("Input", image);
    cv::Mat imageFlt;
    image.convertTo(imageFlt, CV_64F);
    auto [gradientMags, gradientDirs] = calculateGradients(imageFlt);
    cv::Mat magsImage;
    cv::normalize(gradientMags, magsImage, 0, 255, cv::NORM_MINMAX, CV_8U);
    show("Gradient magnitudes", magsImage);
    constexpr size_t cellSize = 8;
    const Histograms<9> cellHistograms = calculateCellHistograms(gradientMags, gradientDirs, cellSize);
    cv::Mat cellImage = visualizeLinearHistograms(cellHistograms);
    show("Cell linear histograms", cellImage);
    const Histograms<36> blockHistograms = normalizeCellHistograms(cellHistograms);
    cv::Mat blockImage = visualizeLinearHistograms(blockHistograms);
    show("Overlapping block linear histograms", blockImage);
    waitForKey();
}
