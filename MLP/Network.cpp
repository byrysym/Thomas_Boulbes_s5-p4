#include "Network.h"

#include <cmath>
#include <cstdint>
#include <fstream>

double sigmoid(double x)
{
    return 1.0 / (1.0 + std::exp(-x));
}

Layer::Layer(int inputCount, int outputCount, std::mt19937& rng)
    : inputCount(inputCount),
    outputCount(outputCount),
    weights(static_cast<size_t>(inputCount)* outputCount),
    biases(outputCount, 0.0),
    inputs(inputCount),
    weightedInputs(outputCount),
    activations(outputCount),
    nodeValues(outputCount),
    weightGradients(static_cast<size_t>(inputCount)* outputCount, 0.0),
    biasGradients(outputCount, 0.0)
{
    std::normal_distribution<double> distribution(0.0, 1.0 / std::sqrt(static_cast<double>(inputCount)));
    for (double& weight : weights)
    {
        weight = distribution(rng);
    }
}

void Layer::forward(const std::vector<double>& input)
{
    inputs = input;
    for (int o = 0; o < outputCount; ++o)
    {
        const double* row = &weights[static_cast<size_t>(o) * inputCount];
        double sum = biases[o];
        for (int i = 0; i < inputCount; ++i)
        {
            sum += input[i] * row[i];
        }
        weightedInputs[o] = sum;
        activations[o] = sigmoid(sum);
    }
}

void Layer::computeOutputNodeValues(const std::vector<double>& expected)
{
    for (int o = 0; o < outputCount; ++o)
    {
        double activation = activations[o];
        double costDerivative = 2.0 * (activation - expected[o]);
        nodeValues[o] = costDerivative * activation * (1.0 - activation);
    }
}

void Layer::computeHiddenNodeValues(const Layer& next)
{
    for (int j = 0; j < outputCount; ++j)
    {
        double sum = 0.0;
        for (int k = 0; k < next.outputCount; ++k)
        {
            sum += next.nodeValues[k] * next.weights[static_cast<size_t>(k) * next.inputCount + j];
        }
        double activation = activations[j];
        nodeValues[j] = sum * activation * (1.0 - activation);
    }
}

void Layer::accumulateGradients()
{
    for (int o = 0; o < outputCount; ++o)
    {
        double* row = &weightGradients[static_cast<size_t>(o) * inputCount];
        for (int i = 0; i < inputCount; ++i)
        {
            row[i] += nodeValues[o] * inputs[i];
        }
        biasGradients[o] += nodeValues[o];
    }
}

void Layer::applyGradients(double learningRate, int batchSize)
{
    double step = learningRate / batchSize;
    for (size_t i = 0; i < weights.size(); ++i)
    {
        weights[i] -= step * weightGradients[i];
        weightGradients[i] = 0.0;
    }
    for (int o = 0; o < outputCount; ++o)
    {
        biases[o] -= step * biasGradients[o];
        biasGradients[o] = 0.0;
    }
}

NeuralNetwork::NeuralNetwork(const std::vector<int>& layerSizes, unsigned seed) : layerSizes(layerSizes)
{
    std::mt19937 rng(seed);
    for (size_t i = 1; i < layerSizes.size(); ++i)
    {
        layers.emplace_back(layerSizes[i - 1], layerSizes[i], rng);
    }
}

const std::vector<double>& NeuralNetwork::forward(const std::vector<double>& input)
{
    const std::vector<double>* current = &input;
    for (Layer& layer : layers)
    {
        layer.forward(*current);
        current = &layer.activations;
    }
    return layers.back().activations;
}

double NeuralNetwork::backpropagate(const std::vector<double>& expected)
{
    Layer& output = layers.back();
    double cost = 0.0;
    for (int o = 0; o < output.outputCount; ++o)
    {
        double difference = expected[o] - output.activations[o];
        cost += difference * difference;
    }

    output.computeOutputNodeValues(expected);
    output.accumulateGradients();
    for (int i = static_cast<int>(layers.size()) - 2; i >= 0; --i)
    {
        layers[i].computeHiddenNodeValues(layers[i + 1]);
        layers[i].accumulateGradients();
    }
    return cost;
}

void NeuralNetwork::applyGradients(double learningRate, int batchSize)
{
    for (Layer& layer : layers)
    {
        layer.applyGradients(learningRate, batchSize);
    }
}

bool NeuralNetwork::save(const std::string& path, const std::vector<std::string>& labels) const
{
    std::ofstream file(path, std::ios::binary);
    if (!file)
    {
        return false;
    }
    auto writeU32 = [&file](uint32_t value) { file.write(reinterpret_cast<const char*>(&value), 4); };

    file.write("MLP1", 4);
    writeU32(static_cast<uint32_t>(layerSizes.size()));
    for (int size : layerSizes)
    {
        writeU32(static_cast<uint32_t>(size));
    }
    writeU32(static_cast<uint32_t>(labels.size()));
    for (const std::string& label : labels)
    {
        writeU32(static_cast<uint32_t>(label.size()));
        file.write(label.data(), static_cast<std::streamsize>(label.size()));
    }
    for (const Layer& layer : layers)
    {
        file.write(reinterpret_cast<const char*>(layer.weights.data()),
            static_cast<std::streamsize>(layer.weights.size() * sizeof(double)));
        file.write(reinterpret_cast<const char*>(layer.biases.data()),
            static_cast<std::streamsize>(layer.biases.size() * sizeof(double)));
    }
    return static_cast<bool>(file);
}

bool NeuralNetwork::load(const std::string& path, NeuralNetwork& network, std::vector<std::string>& labels)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        return false;
    }
    auto readU32 = [&file]()
        {
            uint32_t value = 0;
            file.read(reinterpret_cast<char*>(&value), 4);
            return value;
        };

    char magic[4];
    file.read(magic, 4);
    if (!file || std::string(magic, 4) != "MLP1")
    {
        return false;
    }

    uint32_t layerCount = readU32();
    if (!file || layerCount < 2 || layerCount > 64)
    {
        return false;
    }
    std::vector<int> sizes(layerCount);
    for (int& size : sizes)
    {
        size = static_cast<int>(readU32());
        if (size <= 0 || size > 1000000)
        {
            return false;
        }
    }

    uint32_t labelCount = readU32();
    if (!file || labelCount > 100000)
    {
        return false;
    }
    labels.clear();
    for (uint32_t i = 0; i < labelCount; ++i)
    {
        uint32_t length = readU32();
        if (!file || length > 4096)
        {
            return false;
        }
        std::string label(length, '\0');
        file.read(&label[0], length);
        labels.push_back(label);
    }

    network = NeuralNetwork(sizes, 0);
    for (Layer& layer : network.layers)
    {
        file.read(reinterpret_cast<char*>(layer.weights.data()),
            static_cast<std::streamsize>(layer.weights.size() * sizeof(double)));
        file.read(reinterpret_cast<char*>(layer.biases.data()),
            static_cast<std::streamsize>(layer.biases.size() * sizeof(double)));
    }
    return static_cast<bool>(file);
}