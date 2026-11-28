#pragma once

#include <string>
#include <vector>

constexpr int kImageSize = 32;

struct Sample
{
    std::vector<double> input;
    int label;
};

bool loadDataset(const std::string& directory, std::vector<Sample>& samples, std::vector<std::string>& labels,
    std::string& error);
int countClassImages(const std::string& datasetDirectory, const std::string& label);