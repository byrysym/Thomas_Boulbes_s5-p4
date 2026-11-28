#pragma once

#include <random>
#include <string>
#include <vector>

double sigmoid(double x);

class Layer
{
public:
    Layer(int inputCount, int outputCount, std::mt19937& rng);

    void forward(const std::vector<double>& input);
    void computeOutputNodeValues(const std::vector<double>& expected);
    void computeHiddenNodeValues(const Layer& next);
    void accumulateGradients();
    void applyGradients(double learningRate, int batchSize);

    int inputCount;
    int outputCount;
    std::vector<double> weights;
    std::vector<double> biases;
    std::vector<double> inputs;
    std::vector<double> weightedInputs;
    std::vector<double> activations;
    std::vector<double> nodeValues;
    std::vector<double> weightGradients;
    std::vector<double> biasGradients;
};

class NeuralNetwork
{
public:
    NeuralNetwork() = default;
    NeuralNetwork(const std::vector<int>& layerSizes, unsigned seed);

    const std::vector<double>& forward(const std::vector<double>& input);
    double backpropagate(const std::vector<double>& expected);
    void applyGradients(double learningRate, int batchSize);

    bool save(const std::string& path, const std::vector<std::string>& labels) const;
    static bool load(const std::string& path, NeuralNetwork& network, std::vector<std::string>& labels);

    std::vector<int> layerSizes;
    std::vector<Layer> layers;
};