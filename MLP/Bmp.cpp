#include "Bmp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>

namespace
{

    uint16_t readU16(const std::vector<uint8_t>& bytes, size_t offset)
    {
        return static_cast<uint16_t>(bytes[offset] | (bytes[offset + 1] << 8));
    }

    uint32_t readU32(const std::vector<uint8_t>& bytes, size_t offset)
    {
        return static_cast<uint32_t>(bytes[offset]) | (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
            (static_cast<uint32_t>(bytes[offset + 2]) << 16) | (static_cast<uint32_t>(bytes[offset + 3]) << 24);
    }

    void writeU16(std::vector<uint8_t>& bytes, uint16_t value)
    {
        bytes.push_back(value & 0xFF);
        bytes.push_back(value >> 8);
    }

    void writeU32(std::vector<uint8_t>& bytes, uint32_t value)
    {
        for (int i = 0; i < 4; ++i)
        {
            bytes.push_back((value >> (8 * i)) & 0xFF);
        }
    }

    double toGray(double red, double green, double blue)
    {
        return (0.299 * red + 0.587 * green + 0.114 * blue) / 255.0;
    }

    bool readPalette(const std::vector<uint8_t>& bytes, uint32_t headerSize, uint32_t colorCount,
        int bitsPerPixel, std::vector<double>& palette)
    {
        size_t count = colorCount ? colorCount : (size_t(1) << bitsPerPixel);
        size_t offset = 14 + headerSize;
        if (offset + count * 4 > bytes.size())
        {
            return false;
        }
        for (size_t i = 0; i < count; ++i)
        {
            size_t entry = offset + i * 4;
            palette.push_back(toGray(bytes[entry + 2], bytes[entry + 1], bytes[entry]));
        }
        return true;
    }

    double readPixel(const std::vector<uint8_t>& bytes, size_t row, int x, int bitsPerPixel,
        const std::vector<double>& palette)
    {
        if (bitsPerPixel == 1)
        {
            size_t bit = (bytes[row + x / 8] >> (7 - x % 8)) & 1;
            return bit < palette.size() ? palette[bit] : static_cast<double>(bit);
        }
        if (bitsPerPixel == 8)
        {
            size_t index = bytes[row + x];
            return index < palette.size() ? palette[index] : index / 255.0;
        }
        size_t pixel = row + static_cast<size_t>(x) * (bitsPerPixel / 8);
        return toGray(bytes[pixel + 2], bytes[pixel + 1], bytes[pixel]);
    }

}

bool loadBmp(const std::string& path, GrayImage& image, std::string& error)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = "cannot open " + path;
        return false;
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (bytes.size() < 54 || bytes[0] != 'B' || bytes[1] != 'M')
    {
        error = "not a valid BMP file";
        return false;
    }

    uint32_t dataOffset = readU32(bytes, 10);
    uint32_t headerSize = readU32(bytes, 14);
    if (headerSize < 40)
    {
        error = "unsupported BMP header";
        return false;
    }
    int width = static_cast<int32_t>(readU32(bytes, 18));
    int height = static_cast<int32_t>(readU32(bytes, 22));
    int bitsPerPixel = readU16(bytes, 28);
    uint32_t compression = readU32(bytes, 30);
    uint32_t colorCount = readU32(bytes, 46);
    bool topDown = height < 0;
    height = std::abs(height);

    if (width <= 0 || height <= 0)
    {
        error = "invalid dimensions";
        return false;
    }
    if (compression != 0 && !(compression == 3 && bitsPerPixel == 32))
    {
        error = "compressed BMP not supported";
        return false;
    }
    if (bitsPerPixel != 1 && bitsPerPixel != 8 && bitsPerPixel != 24 && bitsPerPixel != 32)
    {
        error = "unsupported bit depth (use 1, 8, 24 or 32 bits)";
        return false;
    }

    std::vector<double> palette;
    if (bitsPerPixel <= 8 && !readPalette(bytes, headerSize, colorCount, bitsPerPixel, palette))
    {
        error = "truncated palette";
        return false;
    }

    size_t stride = (static_cast<size_t>(width) * bitsPerPixel + 31) / 32 * 4;
    if (dataOffset + stride * static_cast<size_t>(height) > bytes.size())
    {
        error = "truncated pixel data";
        return false;
    }

    image.width = width;
    image.height = height;
    image.pixels.assign(static_cast<size_t>(width) * height, 0.0);
    for (int y = 0; y < height; ++y)
    {
        int sourceRow = topDown ? y : height - 1 - y;
        size_t row = dataOffset + static_cast<size_t>(sourceRow) * stride;
        for (int x = 0; x < width; ++x)
        {
            image.pixels[static_cast<size_t>(y) * width + x] = readPixel(bytes, row, x, bitsPerPixel, palette);
        }
    }
    return true;
}

bool saveBmp(const std::string& path, const GrayImage& image)
{
    size_t stride = (static_cast<size_t>(image.width) * 24 + 31) / 32 * 4;
    uint32_t dataSize = static_cast<uint32_t>(stride * image.height);

    std::vector<uint8_t> bytes;
    bytes.push_back('B');
    bytes.push_back('M');
    writeU32(bytes, 54 + dataSize);
    writeU32(bytes, 0);
    writeU32(bytes, 54);
    writeU32(bytes, 40);
    writeU32(bytes, image.width);
    writeU32(bytes, image.height);
    writeU16(bytes, 1);
    writeU16(bytes, 24);
    writeU32(bytes, 0);
    writeU32(bytes, dataSize);
    writeU32(bytes, 2835);
    writeU32(bytes, 2835);
    writeU32(bytes, 0);
    writeU32(bytes, 0);

    for (int y = image.height - 1; y >= 0; --y)
    {
        size_t rowStart = bytes.size();
        for (int x = 0; x < image.width; ++x)
        {
            double value = std::clamp(image.pixels[static_cast<size_t>(y) * image.width + x], 0.0, 1.0);
            uint8_t gray = static_cast<uint8_t>(std::lround(value * 255.0));
            bytes.push_back(gray);
            bytes.push_back(gray);
            bytes.push_back(gray);
        }
        while (bytes.size() - rowStart < stride)
        {
            bytes.push_back(0);
        }
    }

    std::ofstream file(path, std::ios::binary);
    if (!file)
    {
        return false;
    }
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(file);
}

std::vector<double> toNetworkInput(const GrayImage& image, int size)
{
    std::vector<double> result(static_cast<size_t>(size) * size, 0.0);
    for (int y = 0; y < size; ++y)
    {
        int startY = static_cast<int>(std::floor(static_cast<double>(y) * image.height / size));
        int endY = std::max(startY + 1, static_cast<int>(std::ceil(static_cast<double>(y + 1) * image.height / size)));
        for (int x = 0; x < size; ++x)
        {
            int startX = static_cast<int>(std::floor(static_cast<double>(x) * image.width / size));
            int endX = std::max(startX + 1, static_cast<int>(std::ceil(static_cast<double>(x + 1) * image.width / size)));
            double sum = 0.0;
            int count = 0;
            for (int j = startY; j < endY && j < image.height; ++j)
            {
                for (int i = startX; i < endX && i < image.width; ++i)
                {
                    sum += image.pixels[static_cast<size_t>(j) * image.width + i];
                    ++count;
                }
            }
            result[static_cast<size_t>(y) * size + x] = count ? sum / count : 0.0;
        }
    }

    double mean = 0.0;
    for (double value : result)
    {
        mean += value;
    }
    mean /= static_cast<double>(result.size());
    if (mean > 0.5)
    {
        for (double& value : result)
        {
            value = 1.0 - value;
        }
    }
    return result;
}