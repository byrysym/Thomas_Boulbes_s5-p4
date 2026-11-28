#pragma once

#include <string>
#include <vector>

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<double> pixels;
};

bool loadBmp(const std::string& path, GrayImage& image, std::string& error);
bool saveBmp(const std::string& path, const GrayImage& image);
std::vector<double> toNetworkInput(const GrayImage& image, int size);