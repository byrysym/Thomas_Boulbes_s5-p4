#include "Demo.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include <vector>

#include "bmp.h"
#include "dataset.h"

namespace fs = std::filesystem;

namespace
{

    constexpr double kPi = 3.14159265358979323846;

    using Canvas = std::vector<double>;

    void drawDot(Canvas& canvas, double centerX, double centerY, double radius)
    {
        for (int y = 0; y < kImageSize; ++y)
        {
            for (int x = 0; x < kImageSize; ++x)
            {
                double dx = x - centerX;
                double dy = y - centerY;
                if (dx * dx + dy * dy <= radius * radius)
                {
                    canvas[static_cast<size_t>(y) * kImageSize + x] = 1.0;
                }
            }
        }
    }

    void drawLine(Canvas& canvas, double x0, double y0, double x1, double y1)
    {
        int steps = static_cast<int>(std::max(std::fabs(x1 - x0), std::fabs(y1 - y0)) * 2) + 1;
        for (int i = 0; i <= steps; ++i)
        {
            double t = static_cast<double>(i) / steps;
            drawDot(canvas, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 0.9);
        }
    }

    void drawSquare(Canvas& canvas, double cx, double cy, double size)
    {
        drawLine(canvas, cx - size, cy - size, cx + size, cy - size);
        drawLine(canvas, cx + size, cy - size, cx + size, cy + size);
        drawLine(canvas, cx + size, cy + size, cx - size, cy + size);
        drawLine(canvas, cx - size, cy + size, cx - size, cy - size);
    }

    void drawCircle(Canvas& canvas, double cx, double cy, double radius)
    {
        constexpr int segments = 120;
        for (int i = 0; i < segments; ++i)
        {
            double angle = i * 2.0 * kPi / segments;
            drawDot(canvas, cx + radius * std::cos(angle), cy + radius * std::sin(angle), 0.9);
        }
    }

    void drawCross(Canvas& canvas, double cx, double cy, double size)
    {
        drawLine(canvas, cx - size, cy, cx + size, cy);
        drawLine(canvas, cx, cy - size, cx, cy + size);
    }

    void drawTriangle(Canvas& canvas, double cx, double cy, double size)
    {
        drawLine(canvas, cx, cy - size, cx - size, cy + size);
        drawLine(canvas, cx - size, cy + size, cx + size, cy + size);
        drawLine(canvas, cx + size, cy + size, cx, cy - size);
    }

    void addNoise(Canvas& canvas, std::mt19937& rng)
    {
        std::uniform_real_distribution<double> noise(-0.05, 0.05);
        for (double& value : canvas)
        {
            value = std::clamp(value + noise(rng), 0.0, 1.0);
        }
    }

}

bool generateDemoDataset(const std::string& directory, int imagesPerClass)
{
    using Drawer = void (*)(Canvas&, double, double, double);
    const std::vector<std::pair<std::string, Drawer>> shapes = {
        { "square", drawSquare },{ "circle", drawCircle },{ "cross", drawCross },{ "triangle", drawTriangle } };

    std::mt19937 rng(7);
    std::uniform_real_distribution<double> sizeRange(7.0, 12.0);

    for (const auto& [name, draw] : shapes)
    {
        fs::path classDirectory = fs::path(directory) / name;
        fs::create_directories(classDirectory);
        for (int n = 0; n < imagesPerClass; ++n)
        {
            double size = sizeRange(rng);
            std::uniform_real_distribution<double> positionRange(size + 2.0, kImageSize - 3.0 - size);
            Canvas canvas(static_cast<size_t>(kImageSize) * kImageSize, 0.0);
            draw(canvas, positionRange(rng), positionRange(rng), size);
            addNoise(canvas, rng);

            GrayImage image;
            image.width = kImageSize;
            image.height = kImageSize;
            image.pixels = canvas;
            std::string fileName = name + "_" + std::to_string(n) + ".bmp";
            if (!saveBmp((classDirectory / fileName).string(), image))
            {
                return false;
            }
        }
    }
    return true;
}