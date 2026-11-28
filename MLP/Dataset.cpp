#include "Dataset.h"

#include <algorithm>
#include <cctype>
#include <filesystem>

#include "Bmp.h"

namespace fs = std::filesystem;

namespace
{

    bool hasBmpExtension(const fs::path& path)
    {
        std::string extension = path.extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
            [](unsigned char c) { return std::tolower(c); });
        return extension == ".bmp";
    }

    int loadClass(const fs::path& directory, int label, std::vector<Sample>& samples)
    {
        int loaded = 0;
        for (const auto& entry : fs::directory_iterator(directory))
        {
            if (!entry.is_regular_file() || !hasBmpExtension(entry.path()))
            {
                continue;
            }
            GrayImage image;
            std::string error;
            if (!loadBmp(entry.path().string(), image, error))
            {
                continue;
            }
            samples.push_back({ toNetworkInput(image, kImageSize), label });
            ++loaded;
        }
        return loaded;
    }

}

bool loadDataset(const std::string& directory, std::vector<Sample>& samples, std::vector<std::string>& labels,
    std::string& error)
{
    if (!fs::is_directory(directory))
    {
        error = "Dataset directory not found: " + directory;
        return false;
    }

    std::vector<fs::path> classDirectories;
    for (const auto& entry : fs::directory_iterator(directory))
    {
        if (entry.is_directory())
        {
            classDirectories.push_back(entry.path());
        }
    }
    std::sort(classDirectories.begin(), classDirectories.end());

    for (const fs::path& classDirectory : classDirectories)
    {
        int label = static_cast<int>(labels.size());
        if (loadClass(classDirectory, label, samples) > 0)
        {
            labels.push_back(classDirectory.filename().string());
        }
    }

    if (labels.size() < 2)
    {
        error = "The dataset needs at least 2 classes containing BMP images";
        return false;
    }
    return true;
}

int countClassImages(const std::string& datasetDirectory, const std::string& label)
{
    fs::path directory = fs::path(datasetDirectory) / label;
    if (!fs::is_directory(directory))
    {
        return 0;
    }
    int count = 0;
    for (const auto& entry : fs::directory_iterator(directory))
    {
        if (entry.is_regular_file() && hasBmpExtension(entry.path()))
        {
            ++count;
        }
    }
    return count;
}