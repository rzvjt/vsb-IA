#include "image_io.hpp"
#include "display.hpp"
#include <opencv2/opencv.hpp>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

using std::size_t;



struct GaussianMixtures {
    const double lrnRate;
    const double initSD;
    const double initProb;
    const double matchSigmaFactor;
    const double bgProbThreshold;
    std::vector<cv::Mat> probs;
    std::vector<cv::Mat> means;
    std::vector<cv::Mat> SDs;
};


GaussianMixtures initializeGaussianMixtures(
        const cv::Mat& firstImage,
        const size_t numGaussians,
        const double lrnRate,
        const double initSD,
        const double initProb,
        const double matchSigmaFactor,
        const double bgProbThreshold) {
    GaussianMixtures mixtures = {
        .lrnRate = lrnRate,
        .initSD = initSD,
        .initProb = initProb,
        .matchSigmaFactor = matchSigmaFactor,
        .bgProbThreshold = bgProbThreshold,
        .probs = std::vector<cv::Mat>(numGaussians),
        .means = std::vector<cv::Mat>(numGaussians),
        .SDs = std::vector<cv::Mat>(numGaussians)
    };
    for (size_t i = 0; i < numGaussians; ++i) {
        mixtures.probs[i] = cv::Mat::zeros(firstImage.rows, firstImage.cols, CV_64F);
        mixtures.means[i] = cv::Mat::zeros(firstImage.rows, firstImage.cols, CV_64F);
        mixtures.SDs[i] = cv::Mat::zeros(firstImage.rows, firstImage.cols, CV_64F);
    }
    for (size_t y = 0; y < firstImage.rows; ++y) {
        for (size_t x = 0; x < firstImage.cols; ++x) {
            const double pixelVal = static_cast<double>(firstImage.at<uchar>(y, x));
            mixtures.probs[0].at<double>(y, x) = 1.0;
            mixtures.means[0].at<double>(y, x) = pixelVal;
            mixtures.SDs[0].at<double>(y, x) = initSD;
            for (size_t i = 1; i < numGaussians; ++i) {
                mixtures.probs[i].at<double>(y, x) = 0.0;
                mixtures.means[i].at<double>(y, x) = 0.0;
                mixtures.SDs[i].at<double>(y, x) = initSD * 2.0;
            }
        }
    }
    return mixtures;
}


double gaussianPDF(double x, double mu, double sigma) {
    const double coeff = 1.0 / (sigma * std::sqrt(2.0 * CV_PI));
    const double exponent = -0.5 * std::pow((x - mu) / sigma, 2.0);
    return coeff * std::exp(exponent);
}


cv::Mat updateGaussianMixtures(
        const cv::Mat& image,
        GaussianMixtures& mixtures) {
    constexpr double epsilon = 1e-9;
    const size_t K = mixtures.probs.size();
    cv::Mat segmented = cv::Mat::zeros(image.rows, image.cols, CV_8UC1);
    for (size_t y = 0; y < image.rows; ++y) {
        for (size_t x = 0; x < image.cols; ++x) {
            const double pixelVal = static_cast<double>(image.at<uchar>(y, x));
            std::vector<size_t> sortedIndices(K);
            std::iota(sortedIndices.begin(), sortedIndices.end(), 0);
            std::sort(sortedIndices.begin(), sortedIndices.end(), [&](const size_t a, const size_t b) {
                return mixtures.probs[a].at<double>(y, x) < mixtures.probs[b].at<double>(y, x);
            });
            size_t matchedIdx = K;
            for (size_t i = 0; i < K; ++i) {
                const size_t k = sortedIndices[i];
                const double mu = mixtures.means[k].at<double>(y, x);
                const double sd = mixtures.SDs[k].at<double>(y, x);
                const double diff = std::abs(pixelVal - mu);
                if (diff < mixtures.matchSigmaFactor * sd) matchedIdx = k;
            }
            if (matchedIdx < K) {
                double& mu = mixtures.means[matchedIdx].at<double>(y, x);
                double& sd = mixtures.SDs[matchedIdx].at<double>(y, x);
                double& prob = mixtures.probs[matchedIdx].at<double>(y, x);
                const double pdf = gaussianPDF(pixelVal, mu, sd);
                const double rho = (prob > epsilon) ? mixtures.lrnRate * pdf / prob : mixtures.lrnRate;
                mu = (1.0 - rho) * mu + rho * pixelVal;
                const double variance = (1.0 - rho) * sd * sd + rho * std::pow(pixelVal - mu, 2.0);
                sd = std::sqrt(std::max(variance, epsilon));
                prob = (1.0 - mixtures.lrnRate) * prob + mixtures.lrnRate;
            }
            else {
                matchedIdx = 0;
                double minProb = mixtures.probs[0].at<double>(y, x);
                for (size_t k = 1; k < K; ++k) {
                    const double prob = mixtures.probs[k].at<double>(y, x);
                    if (prob < minProb) {
                        minProb = prob;
                        matchedIdx = k;
                    }
                }
                mixtures.means[matchedIdx].at<double>(y, x) = pixelVal;
                mixtures.SDs[matchedIdx].at<double>(y, x) = mixtures.initSD;
                mixtures.probs[matchedIdx].at<double>(y, x) = mixtures.initProb;
            }
            double totalProb = 0.0;
            for (size_t k = 0; k < K; ++k) {
                totalProb += mixtures.probs[k].at<double>(y, x);
            }
            for (size_t k = 0; k < K; ++k) {
                mixtures.probs[k].at<double>(y, x) /= totalProb;
            }
            const double matchedProb = mixtures.probs[matchedIdx].at<double>(y, x);
            const bool isBackground = matchedProb > mixtures.bgProbThreshold;
            segmented.at<uchar>(y, x) = isBackground ? 0 : 255;
        }
    }
    return segmented;
}


// Frame whose input and foreground mask are saved to results/.
constexpr int SNAPSHOT_FRAME = 300;


int main() {
    cv::VideoCapture cap(imagePath("street.mpg"));
    if (!cap.isOpened()) {
        std::cerr << "Failed to open video: " << imagePath("street.mpg") << std::endl;
        return EXIT_FAILURE;
    }
    cv::Mat frame;
    cap >> frame;
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    GaussianMixtures mixtures = initializeGaussianMixtures(gray, 3, 0.01, 15.0, 0.05, 2.5, 0.6);
    for (int frameIdx = 1; ; ++frameIdx) {
        cap >> frame;
        if (frame.empty()) break;
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::Mat segmented = updateGaussianMixtures(gray, mixtures);
        if (frameIdx == SNAPSHOT_FRAME) {
            // Saved at half size, to keep results/ small.
            cv::Mat frameSmall, segmentedSmall;
            cv::resize(frame, frameSmall, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
            cv::resize(segmented, segmentedSmall, cv::Size(), 0.5, 0.5, cv::INTER_NEAREST);
            show("Original", frameSmall);
            show("Foreground mask", segmentedSmall);
            if (noWait()) break;
        } else {
            cv::imshow("Original", frame);
            cv::imshow("Foreground mask", segmented);
        }
        const int key = cv::waitKey(1);
        if (key == 'q') break;
    }
    cap.release();
    waitForKey();
}
