#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "Bmp.h"
#include "Classifier.h"
#include "Dataset.h"
#include "Demo.h"
#include "Gui.h"
#include "Network.h"
#include "Trainer.h"

namespace
{

    std::vector<int> parseHiddenLayers(const std::string& text)
    {
        std::vector<int> sizes;
        std::stringstream stream(text);
        std::string token;
        while (std::getline(stream, token, ','))
        {
            int size = std::atoi(token.c_str());
            if (size > 0)
            {
                sizes.push_back(size);
            }
        }
        return sizes;
    }

    void printProgress(const TrainingStatus& status)
    {
        if (!status.hasAccuracy)
        {
            return;
        }
        std::cout << "epoch " << std::setw(4) << status.epoch << "/" << status.totalEpochs << "  mean cost "
            << std::fixed << std::setprecision(4) << status.cost << "  train accuracy "
            << std::setprecision(1) << status.trainAccuracy << "%";
        if (status.hasValidation)
        {
            std::cout << "  validation " << status.validationAccuracy << "%";
        }
        std::cout << "\n";
    }

    int runTrain(int argc, char** argv)
    {
        if (argc < 4)
        {
            std::cerr << "usage: train <dataset> <model.bin> [epochs] [learning_rate] [hidden] [batch]\n";
            return 1;
        }

        TrainingOptions options;
        options.datasetPath = argv[2];
        options.modelPath = argv[3];
        if (argc > 4)
        {
            options.epochs = std::atoi(argv[4]);
        }
        if (argc > 5)
        {
            options.learningRate = std::atof(argv[5]);
        }
        options.hiddenLayers = parseHiddenLayers(argc > 6 ? argv[6] : "64");
        if (argc > 7)
        {
            options.batchSize = std::max(1, std::atoi(argv[7]));
        }
        if (options.hiddenLayers.empty())
        {
            std::cerr << "invalid hidden layers (e.g. 64 or 64,32)\n";
            return 1;
        }

        TrainingCallbacks callbacks;
        callbacks.log = [](const std::string& message) { std::cout << message << "\n"; };
        callbacks.progress = printProgress;
        return trainModel(options, callbacks) ? 0 : 1;
    }

    int runPredict(int argc, char** argv)
    {
        if (argc < 4)
        {
            std::cerr << "usage: predict <model.bin> <image.bmp>\n";
            return 1;
        }
        NeuralNetwork network;
        std::vector<std::string> labels;
        if (!NeuralNetwork::load(argv[2], network, labels))
        {
            std::cerr << "Unreadable model: " << argv[2] << "\n";
            return 1;
        }
        if (network.layerSizes.front() != kImageSize * kImageSize)
        {
            std::cerr << "Incompatible model.\n";
            return 1;
        }

        GrayImage image;
        std::string error;
        if (!loadBmp(argv[3], image, error))
        {
            std::cerr << "BMP error: " << error << "\n";
            return 1;
        }

        std::vector<Prediction> predictions = classify(network, labels, image);
        for (const Prediction& prediction : predictions)
        {
            int barLength = static_cast<int>(std::lround(prediction.score * 30));
            std::cout << std::setw(14) << std::left << prediction.label << std::right << std::fixed
                << std::setprecision(3) << prediction.score << "  " << std::string(barLength, '#') << "\n";
        }
        std::cout << "=> " << predictions.front().label << "\n";
        return 0;
    }

    int runNewCanvas(int argc, char** argv)
    {
        if (argc < 3)
        {
            std::cerr << "usage: new <file.bmp> [size]\n";
            return 1;
        }
        int size = argc > 3 ? std::max(32, std::atoi(argv[3])) : 256;
        GrayImage image;
        image.width = size;
        image.height = size;
        image.pixels.assign(static_cast<size_t>(size) * size, 1.0);
        if (!saveBmp(argv[2], image))
        {
            std::cerr << "Write failed\n";
            return 1;
        }
        std::cout << "Canvas " << size << "x" << size << " created: " << argv[2] << "\n";
        return 0;
    }

    int runGenerateDemo(int argc, char** argv)
    {
        if (argc < 3)
        {
            std::cerr << "usage: gen-demo <directory> [images_per_class]\n";
            return 1;
        }
        int imagesPerClass = argc > 3 ? std::atoi(argv[3]) : 120;
        if (!generateDemoDataset(argv[2], imagesPerClass))
        {
            std::cerr << "Generation failed\n";
            return 1;
        }
        std::cout << "Demo dataset generated in " << argv[2] << " (" << imagesPerClass << " images per class)\n";
        return 0;
    }

}

int main(int argc, char** argv)
{
    if (argc == 1)
    {
        return runGui();
    }

    attachParentConsole();
    std::string command = argv[1];
    if (command == "train")
    {
        return runTrain(argc, argv);
    }
    if (command == "predict")
    {
        return runPredict(argc, argv);
    }
    if (command == "new")
    {
        return runNewCanvas(argc, argv);
    }
    if (command == "gen-demo")
    {
        return runGenerateDemo(argc, argv);
    }
    std::cout << "Commands: new | gen-demo | train | predict (no argument opens the window)\n";
    return 1;
}