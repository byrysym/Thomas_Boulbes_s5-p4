#pragma once

#include <string>
#include <vector>

#include "Bmp.h"
#include "Network.h"

struct Prediction
{
    std::string label;
    double score;
};

std::vector<Prediction> classify(NeuralNetwork& network, const std::vector<std::string>& labels,
    const GrayImage& image);