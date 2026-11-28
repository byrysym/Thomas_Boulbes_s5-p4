#include "Classifier.h"

#include <algorithm>

#include "Dataset.h"

std::vector<Prediction> classify(NeuralNetwork& network, const std::vector<std::string>& labels,
    const GrayImage& image)
{
    const std::vector<double>& output = network.forward(toNetworkInput(image, kImageSize));
    std::vector<Prediction> predictions;
    for (size_t i = 0; i < output.size() && i < labels.size(); ++i)
    {
        predictions.push_back({ labels[i], output[i] });
    }
    std::sort(predictions.begin(), predictions.end(),
        [](const Prediction& a, const Prediction& b) { return a.score > b.score; });
    return predictions;
}