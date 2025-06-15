#include "plot.hpp"
#include <algorithm>
#include <array>
#include <cstdio>

using std::size_t;


cv::Scalar paletteColor(size_t i) {
    static const std::array<cv::Scalar, 8> palette = {
        cv::Scalar(40, 40, 220),    // red
        cv::Scalar(60, 170, 40),    // green
        cv::Scalar(220, 110, 30),   // blue
        cv::Scalar(20, 160, 230),   // orange
        cv::Scalar(170, 60, 160),   // purple
        cv::Scalar(170, 160, 20),   // teal
        cv::Scalar(90, 90, 90),     // gray
        cv::Scalar(130, 90, 200),   // pink
    };
    return palette[i % palette.size()];
}


cv::Point2d objectCentroid(const cv::Mat& indexed, const size_t idx) {
    double sumX = 0.0, sumY = 0.0, count = 0.0;
    for (int y = 0; y < indexed.rows; ++y) {
        for (int x = 0; x < indexed.cols; ++x) {
            if (indexed.at<double>(y, x) == static_cast<double>(idx)) {
                sumX += x;
                sumY += y;
                count += 1.0;
            }
        }
    }
    return count > 0.0 ? cv::Point2d(sumX / count, sumY / count) : cv::Point2d(0.0, 0.0);
}


static void putOutlinedText(cv::Mat& image, const std::string& text, cv::Point origin,
                            const double fontScale, const cv::Scalar& color) {
    int baseline = 0;
    const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, fontScale, 1, &baseline);
    origin.x = std::clamp(origin.x, 2, std::max(2, image.cols - size.width - 2));
    origin.y = std::clamp(origin.y, size.height + 2, std::max(size.height + 2, image.rows - baseline - 2));
    cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(255, 255, 255), 3, cv::LINE_AA);
    cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, fontScale, color, 1, cv::LINE_AA);
}


cv::Mat labelObjects(
        const cv::Mat& gray,
        const cv::Mat& indexed,
        const std::vector<cv::Scalar>& colors,
        const std::vector<std::string>& labels,
        const int scale) {
    cv::Mat color;
    cv::cvtColor(gray, color, cv::COLOR_GRAY2BGR);
    color = color / 3 + cv::Scalar(170, 170, 170);    // light background
    for (int y = 0; y < indexed.rows; ++y) {
        for (int x = 0; x < indexed.cols; ++x) {
            const int idx = static_cast<int>(indexed.at<double>(y, x));
            if (idx >= 1 && idx <= static_cast<int>(colors.size())) {
                const cv::Scalar& c = colors[idx - 1];
                color.at<cv::Vec3b>(y, x) = cv::Vec3b(c[0], c[1], c[2]);
            }
        }
    }
    cv::Mat result;
    cv::resize(color, result, cv::Size(), scale, scale, cv::INTER_NEAREST);
    for (size_t i = 0; i < labels.size() && i < colors.size(); ++i) {
        const cv::Point2d centre = objectCentroid(indexed, i + 1) * scale;
        int baseline = 0;
        const cv::Size size = cv::getTextSize(labels[i], cv::FONT_HERSHEY_SIMPLEX, 0.4, 1, &baseline);
        const cv::Point origin(centre.x - size.width / 2, centre.y - 6);
        putOutlinedText(result, labels[i], origin, 0.4, cv::Scalar(0, 0, 0));
    }
    return result;
}


cv::Mat featurePlot(const std::vector<PlotPoint>& points, const int size) {
    const int margin = 50;
    cv::Mat plot(size, size, CV_8UC3, cv::Scalar(255, 255, 255));
    if (points.empty()) return plot;
    double f1Min = points[0].position.feature1, f1Max = f1Min;
    double f2Min = points[0].position.feature2, f2Max = f2Min;
    for (const PlotPoint& p : points) {
        f1Min = std::min(f1Min, p.position.feature1);
        f1Max = std::max(f1Max, p.position.feature1);
        f2Min = std::min(f2Min, p.position.feature2);
        f2Max = std::max(f2Max, p.position.feature2);
    }
    const double f1Range = f1Max - f1Min + 1e-10;
    const double f2Range = f2Max - f2Min + 1e-10;
    const int inner = size - 2 * margin;
    auto toPixel = [&](const Features& f) {
        const double x = (f.feature1 - f1Min) / f1Range * inner + margin;
        const double y = (1.0 - (f.feature2 - f2Min) / f2Range) * inner + margin;
        return cv::Point(static_cast<int>(x), static_cast<int>(y));
    };

    // Axes with their ranges.
    const cv::Scalar axisColor(120, 120, 120);
    const cv::Point origin(margin - 15, size - margin + 15);
    cv::line(plot, origin, cv::Point(size - margin + 15, origin.y), axisColor, 1, cv::LINE_AA);
    cv::line(plot, origin, cv::Point(origin.x, margin - 15), axisColor, 1, cv::LINE_AA);
    char text[64];
    std::snprintf(text, sizeof(text), "F1 %.3g .. %.3g", f1Min, f1Max);
    cv::putText(plot, text, cv::Point(margin, size - 12), cv::FONT_HERSHEY_SIMPLEX, 0.4, axisColor, 1, cv::LINE_AA);
    std::snprintf(text, sizeof(text), "F2 %.3g .. %.3g", f2Min, f2Max);
    cv::putText(plot, text, cv::Point(8, 20), cv::FONT_HERSHEY_SIMPLEX, 0.4, axisColor, 1, cv::LINE_AA);

    for (const PlotPoint& p : points) {
        if (p.large) continue;
        cv::circle(plot, toPixel(p.position), 4, p.color, cv::FILLED, cv::LINE_AA);
    }
    for (const PlotPoint& p : points) {
        if (!p.large) continue;
        const cv::Point centre = toPixel(p.position);
        cv::circle(plot, centre, 8, p.color, cv::FILLED, cv::LINE_AA);
        cv::circle(plot, centre, 8, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
    for (const PlotPoint& p : points) {
        if (p.label.empty()) continue;
        const cv::Point centre = toPixel(p.position);
        putOutlinedText(plot, p.label, cv::Point(centre.x + 10, centre.y - 8), p.large ? 0.5 : 0.35, p.color);
    }
    return plot;
}
