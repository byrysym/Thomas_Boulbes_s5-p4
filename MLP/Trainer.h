#pragma once

#include <atomic>
#include <functional>
#include <string>
#include <vector>

struct TrainingOptions
{
    std::string datasetPath;
    std::string modelPath;
    int epochs = 60;
    double learningRate = 0.5;
    std::vector<int> hiddenLayers{ 64 };
    int batchSize = 16;
};

struct TrainingStatus
{
    int epoch = 0;
    int totalEpochs = 0;
    double cost = 0.0;
    bool hasAccuracy = false;
    double trainAccuracy = 0.0;
    bool hasValidation = false;
    double validationAccuracy = 0.0;
};

struct TrainingCallbacks
{
    std::function<void(const std::string&)> log;
    std::function<void(const TrainingStatus&)> progress;
    const std::atomic<bool>* cancel = nullptr;
};

bool trainModel(const TrainingOptions& options, const TrainingCallbacks& callbacks);