#include "Trainer.h"

#include <algorithm>
#include <numeric>
#include <random>

#include "Dataset.h"
#include "Network.h"

namespace
{

    void writeLog(const TrainingCallbacks& callbacks, const std::string& message)
    {
        if (callbacks.log)
        {
            callbacks.log(message);
        }
    }

    bool isCancelled(const TrainingCallbacks& callbacks)
    {
        return callbacks.cancel != nullptr && callbacks.cancel->load();
    }

    std::vector<double> oneHot(int label, size_t classCount)
    {
        std::vector<double> expected(classCount, 0.0);
        expected[label] = 1.0;
        return expected;
    }

    int argMax(const std::vector<double>& values)
    {
        return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
    }

    double computeAccuracy(NeuralNetwork& network, const std::vector<Sample>& samples, const std::vector<int>& indices)
    {
        if (indices.empty())
        {
            return 0.0;
        }
        int correct = 0;
        for (int index : indices)
        {
            if (argMax(network.forward(samples[index].input)) == samples[index].label)
            {
                ++correct;
            }
        }
        return 100.0 * correct / static_cast<double>(indices.size());
    }

    double trainEpoch(NeuralNetwork& network, const std::vector<Sample>& samples, std::vector<int>& indices,
        const TrainingOptions& options, size_t classCount, std::mt19937& rng)
    {
        std::shuffle(indices.begin(), indices.end(), rng);
        double totalCost = 0.0;
        for (size_t start = 0; start < indices.size(); start += options.batchSize)
        {
            size_t end = std::min(indices.size(), start + options.batchSize);
            for (size_t i = start; i < end; ++i)
            {
                const Sample& sample = samples[indices[i]];
                network.forward(sample.input);
                totalCost += network.backpropagate(oneHot(sample.label, classCount));
            }
            network.applyGradients(options.learningRate, static_cast<int>(end - start));
        }
        return totalCost / static_cast<double>(indices.size());
    }

    NeuralNetwork loadOrCreateNetwork(const TrainingOptions& options, const std::vector<std::string>& labels,
        const TrainingCallbacks& callbacks)
    {
        NeuralNetwork network;
        std::vector<std::string> savedLabels;
        if (NeuralNetwork::load(options.modelPath, network, savedLabels))
        {
            bool compatible = savedLabels == labels && network.layerSizes.front() == kImageSize * kImageSize &&
                network.layerSizes.back() == static_cast<int>(labels.size());
            if (compatible)
            {
                writeLog(callbacks, "Resuming training from the saved model");
                return network;
            }
            writeLog(callbacks, "The saved model does not match the dataset classes, starting a new one");
        }

        std::vector<int> layerSizes{ kImageSize * kImageSize };
        layerSizes.insert(layerSizes.end(), options.hiddenLayers.begin(), options.hiddenLayers.end());
        layerSizes.push_back(static_cast<int>(labels.size()));
        std::random_device device;
        return NeuralNetwork(layerSizes, device());
    }

}

bool trainModel(const TrainingOptions& options, const TrainingCallbacks& callbacks)
{
    std::vector<Sample> samples;
    std::vector<std::string> labels;
    std::string error;
    if (!loadDataset(options.datasetPath, samples, labels, error))
    {
        writeLog(callbacks, error);
        return false;
    }
    writeLog(callbacks, "Loaded " + std::to_string(samples.size()) + " images in " +
        std::to_string(labels.size()) + " classes");

    NeuralNetwork network = loadOrCreateNetwork(options, labels, callbacks);

    std::vector<int> indices(samples.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 splitRng(1234);
    std::shuffle(indices.begin(), indices.end(), splitRng);
    size_t validationCount = samples.size() >= 20 ? samples.size() / 5 : 0;
    std::vector<int> validationIndices(indices.begin(), indices.begin() + validationCount);
    std::vector<int> trainIndices(indices.begin() + validationCount, indices.end());

    std::random_device device;
    std::mt19937 rng(device());

    for (int epoch = 1; epoch <= options.epochs && !isCancelled(callbacks); ++epoch)
    {
        TrainingStatus status;
        status.epoch = epoch;
        status.totalEpochs = options.epochs;
        status.cost = trainEpoch(network, samples, trainIndices, options, labels.size(), rng);
        if (epoch == 1 || epoch % 5 == 0 || epoch == options.epochs)
        {
            status.hasAccuracy = true;
            status.trainAccuracy = computeAccuracy(network, samples, trainIndices);
            status.hasValidation = !validationIndices.empty();
            status.validationAccuracy = computeAccuracy(network, samples, validationIndices);
        }
        if (callbacks.progress)
        {
            callbacks.progress(status);
        }
    }

    if (!network.save(options.modelPath, labels))
    {
        writeLog(callbacks, "Cannot write " + options.modelPath);
        return false;
    }
    writeLog(callbacks, "Model saved to " + options.modelPath);
    return true;
}