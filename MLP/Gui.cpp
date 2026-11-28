#include "gui.h"

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commdlg.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "Bmp.h"
#include "Classifier.h"
#include "Dataset.h"
#include "Network.h"
#include "Trainer.h"

#ifdef _MSC_VER
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(linker, "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#endif

namespace fs = std::filesystem;

namespace
{

    constexpr int kCanvasSize = 256;
    constexpr int kBrushRadius = 9;
    constexpr int kSavedImageSize = 64;
    constexpr int kWindowWidth = 700;
    constexpr int kWindowHeight = 400;
    constexpr UINT kMessageStatus = WM_APP + 1;
    constexpr UINT kMessageTrainingDone = WM_APP + 2;
    constexpr const wchar_t* kWindowClassName = L"MlpMainWindow";
    constexpr const wchar_t* kCanvasClassName = L"MlpCanvas";

    enum ControlId
    {
        kIdClear = 101,
        kIdLoad,
        kIdRecognize,
        kIdAddToDataset,
        kIdTrain
    };

    struct Canvas
    {
        std::vector<double> pixels = std::vector<double>(kCanvasSize * kCanvasSize, 0.0);
        bool drawing = false;
        POINT lastPoint{ 0, 0 };
    };

    struct App
    {
        HWND window = nullptr;
        HWND canvasWindow = nullptr;
        HWND labelEdit = nullptr;
        HWND epochsEdit = nullptr;
        HWND resultBox = nullptr;
        HWND statusText = nullptr;
        HWND trainButton = nullptr;
        Canvas canvas;
        NeuralNetwork network;
        std::vector<std::string> labels;
        bool modelLoaded = false;
        bool training = false;
        std::thread trainingThread;
        std::atomic<bool> cancelRequested{ false };
        fs::path baseDirectory;
    };

    std::wstring toWide(const std::string& text)
    {
        if (text.empty())
        {
            return L"";
        }
        int length = MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, nullptr, 0);
        std::wstring result(length, L'\0');
        MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, &result[0], length);
        result.resize(length - 1);
        return result;
    }

    std::string toNarrow(const std::wstring& text)
    {
        if (text.empty())
        {
            return "";
        }
        int length = WideCharToMultiByte(CP_ACP, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
        std::string result(length, '\0');
        WideCharToMultiByte(CP_ACP, 0, text.c_str(), -1, &result[0], length, nullptr, nullptr);
        result.resize(length - 1);
        return result;
    }

    std::wstring readText(HWND control)
    {
        int length = GetWindowTextLengthW(control);
        std::wstring text(length + 1, L'\0');
        GetWindowTextW(control, &text[0], length + 1);
        text.resize(length);
        return text;
    }

    void setText(HWND control, const std::wstring& text)
    {
        SetWindowTextW(control, text.c_str());
    }

    void postStatus(HWND window, const std::string& text)
    {
        PostMessageW(window, kMessageStatus, 0, reinterpret_cast<LPARAM>(new std::wstring(toWide(text))));
    }

    std::string describeProgress(const TrainingStatus& status)
    {
        char buffer[160];
        std::snprintf(buffer, sizeof(buffer), "Epoch %d/%d   cost %.4f", status.epoch, status.totalEpochs, status.cost);
        std::string text = buffer;
        if (status.hasAccuracy)
        {
            std::snprintf(buffer, sizeof(buffer), "   train %.1f%%", status.trainAccuracy);
            text += buffer;
        }
        if (status.hasValidation)
        {
            std::snprintf(buffer, sizeof(buffer), "   validation %.1f%%", status.validationAccuracy);
            text += buffer;
        }
        return text;
    }

    std::string sanitizeLabel(const std::wstring& text)
    {
        std::string label;
        for (wchar_t c : text)
        {
            bool allowed = c < 128 && (std::isalnum(static_cast<unsigned char>(c)) || c == L'_' || c == L'-');
            if (!allowed)
            {
                return "";
            }
            label.push_back(static_cast<char>(c));
        }
        return label;
    }

    fs::path executableDirectory()
    {
        wchar_t buffer[MAX_PATH];
        DWORD length = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
        return fs::path(std::wstring(buffer, length)).parent_path();
    }

    POINT pointFromLParam(LPARAM lParam)
    {
        POINT point;
        point.x = static_cast<short>(LOWORD(lParam));
        point.y = static_cast<short>(HIWORD(lParam));
        return point;
    }

    void stampBrush(Canvas& canvas, int centerX, int centerY)
    {
        for (int y = centerY - kBrushRadius; y <= centerY + kBrushRadius; ++y)
        {
            for (int x = centerX - kBrushRadius; x <= centerX + kBrushRadius; ++x)
            {
                if (x < 0 || y < 0 || x >= kCanvasSize || y >= kCanvasSize)
                {
                    continue;
                }
                int dx = x - centerX;
                int dy = y - centerY;
                if (dx * dx + dy * dy <= kBrushRadius * kBrushRadius)
                {
                    canvas.pixels[static_cast<size_t>(y) * kCanvasSize + x] = 1.0;
                }
            }
        }
    }

    void drawStroke(Canvas& canvas, POINT from, POINT to)
    {
        int deltaX = static_cast<int>(std::abs(to.x - from.x));
        int deltaY = static_cast<int>(std::abs(to.y - from.y));
        int steps = std::max({ deltaX, deltaY, 1 });
        for (int i = 0; i <= steps; ++i)
        {
            double t = static_cast<double>(i) / steps;
            stampBrush(canvas, static_cast<int>(std::lround(from.x + (to.x - from.x) * t)),
                static_cast<int>(std::lround(from.y + (to.y - from.y) * t)));
        }
    }

    void paintCanvas(HWND window, const Canvas& canvas)
    {
        PAINTSTRUCT paint;
        HDC context = BeginPaint(window, &paint);

        std::vector<uint32_t> bitmap(canvas.pixels.size());
        for (size_t i = 0; i < bitmap.size(); ++i)
        {
            unsigned gray = static_cast<unsigned>(std::lround(std::clamp(canvas.pixels[i], 0.0, 1.0) * 255.0));
            bitmap[i] = (gray << 16) | (gray << 8) | gray;
        }

        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = kCanvasSize;
        info.bmiHeader.biHeight = -kCanvasSize;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;
        StretchDIBits(context, 0, 0, kCanvasSize, kCanvasSize, 0, 0, kCanvasSize, kCanvasSize, bitmap.data(), &info,
            DIB_RGB_COLORS, SRCCOPY);

        EndPaint(window, &paint);
    }

    LRESULT CALLBACK canvasProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam)
    {
        if (message == WM_NCCREATE)
        {
            const CREATESTRUCTW* create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
            return DefWindowProcW(window, message, wParam, lParam);
        }

        Canvas* canvas = reinterpret_cast<Canvas*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        if (canvas == nullptr)
        {
            return DefWindowProcW(window, message, wParam, lParam);
        }

        switch (message)
        {
        case WM_ERASEBKGND:
        {
            return 1;
        }
        case WM_LBUTTONDOWN:
        {
            canvas->lastPoint = pointFromLParam(lParam);
            canvas->drawing = true;
            SetCapture(window);
            stampBrush(*canvas, canvas->lastPoint.x, canvas->lastPoint.y);
            InvalidateRect(window, nullptr, FALSE);
            return 0;
        }
        case WM_MOUSEMOVE:
        {
            if (canvas->drawing)
            {
                POINT current = pointFromLParam(lParam);
                drawStroke(*canvas, canvas->lastPoint, current);
                canvas->lastPoint = current;
                InvalidateRect(window, nullptr, FALSE);
            }
            return 0;
        }
        case WM_LBUTTONUP:
        {
            canvas->drawing = false;
            ReleaseCapture();
            return 0;
        }
        case WM_PAINT:
        {
            paintCanvas(window, *canvas);
            return 0;
        }
        default:
        {
            return DefWindowProcW(window, message, wParam, lParam);
        }
        }
    }

    HWND createControl(HWND parent, const wchar_t* className, const wchar_t* text, DWORD style, int x, int y, int width,
        int height, int id)
    {
        HWND control = CreateWindowExW(0, className, text, WS_CHILD | WS_VISIBLE | style, x, y, width, height, parent,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), GetModuleHandleW(nullptr),
            nullptr);
        SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(GetStockObject(DEFAULT_GUI_FONT)), TRUE);
        return control;
    }

    void createInterface(App& app)
    {
        HWND window = app.window;
        app.canvasWindow = CreateWindowExW(0, kCanvasClassName, L"", WS_CHILD | WS_VISIBLE | WS_BORDER, 20, 20,
            kCanvasSize + 2, kCanvasSize + 2, window, nullptr,
            GetModuleHandleW(nullptr), &app.canvas);

        createControl(window, L"BUTTON", L"Clear", BS_PUSHBUTTON, 20, 290, 74, 28, kIdClear);
        createControl(window, L"BUTTON", L"Load BMP", BS_PUSHBUTTON, 100, 290, 84, 28, kIdLoad);
        createControl(window, L"BUTTON", L"Recognize", BS_PUSHBUTTON, 190, 290, 88, 28, kIdRecognize);

        createControl(window, L"STATIC", L"Class name:", SS_LEFT, 20, 338, 76, 20, 0);
        app.labelEdit = createControl(window, L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 98, 334, 90, 24, 0);
        createControl(window, L"BUTTON", L"Add to dataset", BS_PUSHBUTTON, 194, 332, 84, 28, kIdAddToDataset);

        createControl(window, L"STATIC", L"Result", SS_LEFT, 300, 20, 380, 18, 0);
        app.resultBox = createControl(window, L"EDIT", L"", WS_BORDER | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL,
            300, 42, 380, 150, 0);
        SendMessageW(app.resultBox, WM_SETFONT, reinterpret_cast<WPARAM>(GetStockObject(ANSI_FIXED_FONT)), TRUE);

        createControl(window, L"STATIC", L"Epochs:", SS_LEFT, 300, 214, 54, 20, 0);
        app.epochsEdit = createControl(window, L"EDIT", L"30", WS_BORDER | ES_AUTOHSCROLL | ES_NUMBER, 356, 210, 50,
            24, 0);
        app.trainButton = createControl(window, L"BUTTON", L"Train", BS_PUSHBUTTON, 416, 208, 110, 28, kIdTrain);

        app.statusText = createControl(window, L"STATIC", L"", SS_LEFT, 300, 250, 380, 130, 0);
    }

    void reloadModel(App& app)
    {
        NeuralNetwork network;
        std::vector<std::string> labels;
        std::string path = (app.baseDirectory / "model.bin").string();
        if (NeuralNetwork::load(path, network, labels) && network.layerSizes.front() == kImageSize * kImageSize)
        {
            app.network = std::move(network);
            app.labels = std::move(labels);
            app.modelLoaded = true;
        }
    }

    GrayImage canvasImage(const Canvas& canvas)
    {
        GrayImage image;
        image.width = kCanvasSize;
        image.height = kCanvasSize;
        image.pixels = canvas.pixels;
        return image;
    }

    void onClear(App& app)
    {
        std::fill(app.canvas.pixels.begin(), app.canvas.pixels.end(), 0.0);
        InvalidateRect(app.canvasWindow, nullptr, FALSE);
    }

    void onLoadImage(App& app)
    {
        wchar_t path[MAX_PATH] = L"";
        OPENFILENAMEW dialog{};
        dialog.lStructSize = sizeof(dialog);
        dialog.hwndOwner = app.window;
        dialog.lpstrFilter = L"BMP images (*.bmp)\0*.bmp\0";
        dialog.lpstrFile = path;
        dialog.nMaxFile = MAX_PATH;
        dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
        if (!GetOpenFileNameW(&dialog))
        {
            return;
        }

        GrayImage image;
        std::string error;
        if (!loadBmp(toNarrow(path), image, error))
        {
            setText(app.statusText, L"Cannot load the image: " + toWide(error));
            return;
        }
        app.canvas.pixels = toNetworkInput(image, kCanvasSize);
        InvalidateRect(app.canvasWindow, nullptr, FALSE);
    }

    void onRecognize(App& app)
    {
        if (!app.modelLoaded)
        {
            setText(app.resultBox, L"No model yet.\r\nAdd drawings to the dataset, then press Train.");
            return;
        }

        std::vector<Prediction> predictions = classify(app.network, app.labels, canvasImage(app.canvas));
        std::string text;
        for (size_t i = 0; i < predictions.size(); ++i)
        {
            char score[32];
            std::snprintf(score, sizeof(score), "%.3f", predictions[i].score);
            int barLength = static_cast<int>(std::lround(predictions[i].score * 20));
            text += (i == 0 ? "=> " : "   ") + predictions[i].label + "  " + score + "  " +
                std::string(barLength, '#') + "\r\n";
        }
        setText(app.resultBox, toWide(text));
    }

    void onAddToDataset(App& app)
    {
        bool empty = std::all_of(app.canvas.pixels.begin(), app.canvas.pixels.end(),
            [](double value) { return value == 0.0; });
        if (empty)
        {
            setText(app.statusText, L"The canvas is empty, draw something first.");
            return;
        }

        std::string label = sanitizeLabel(readText(app.labelEdit));
        if (label.empty())
        {
            setText(app.statusText, L"Enter a class name using only letters, digits, - or _ .");
            return;
        }

        fs::path datasetDirectory = app.baseDirectory / "dataset";
        fs::path classDirectory = datasetDirectory / label;
        std::error_code error;
        fs::create_directories(classDirectory, error);

        GrayImage image;
        image.width = kSavedImageSize;
        image.height = kSavedImageSize;
        image.pixels = toNetworkInput(canvasImage(app.canvas), kSavedImageSize);

        long long timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count();
        fs::path file = classDirectory / (std::to_string(timestamp) + ".bmp");
        if (!saveBmp(file.string(), image))
        {
            setText(app.statusText, L"Cannot write " + toWide(file.string()));
            return;
        }

        int count = countClassImages(datasetDirectory.string(), label);
        setText(app.statusText, L"Added to class '" + toWide(label) + L"' (" + std::to_wstring(count) +
            L" images).\r\nDataset folder: " + toWide(datasetDirectory.string()));
    }

    void onTrain(App& app)
    {
        if (app.training)
        {
            app.cancelRequested = true;
            setText(app.trainButton, L"Stopping...");
            return;
        }

        int epochs = _wtoi(readText(app.epochsEdit).c_str());
        if (epochs <= 0)
        {
            setText(app.statusText, L"Epochs must be a positive number.");
            return;
        }

        TrainingOptions options;
        options.datasetPath = (app.baseDirectory / "dataset").string();
        options.modelPath = (app.baseDirectory / "model.bin").string();
        options.epochs = epochs;

        app.cancelRequested = false;
        app.training = true;
        setText(app.trainButton, L"Stop");

        HWND window = app.window;
        const std::atomic<bool>* cancel = &app.cancelRequested;
        app.trainingThread = std::thread(
            [options, window, cancel]()
            {
                TrainingCallbacks callbacks;
                callbacks.cancel = cancel;
                callbacks.log = [window](const std::string& message) { postStatus(window, message); };
                callbacks.progress = [window](const TrainingStatus& status)
                    { postStatus(window, describeProgress(status)); };
                bool success = trainModel(options, callbacks);
                PostMessageW(window, kMessageTrainingDone, success ? 1 : 0, 0);
            });
    }

    void onTrainingDone(App& app, bool success)
    {
        if (app.trainingThread.joinable())
        {
            app.trainingThread.join();
        }
        app.training = false;
        setText(app.trainButton, L"Train");
        if (success)
        {
            reloadModel(app);
        }
    }

    void onCommand(App& app, int id)
    {
        switch (id)
        {
        case kIdClear:
        {
            onClear(app);
            break;
        }
        case kIdLoad:
        {
            onLoadImage(app);
            break;
        }
        case kIdRecognize:
        {
            onRecognize(app);
            break;
        }
        case kIdAddToDataset:
        {
            onAddToDataset(app);
            break;
        }
        case kIdTrain:
        {
            onTrain(app);
            break;
        }
        default:
        {
            break;
        }
        }
    }

    LRESULT CALLBACK mainProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam)
    {
        if (message == WM_NCCREATE)
        {
            const CREATESTRUCTW* create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
            return DefWindowProcW(window, message, wParam, lParam);
        }

        App* app = reinterpret_cast<App*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        if (app == nullptr)
        {
            return DefWindowProcW(window, message, wParam, lParam);
        }

        switch (message)
        {
        case WM_CREATE:
        {
            app->window = window;
            createInterface(*app);
            reloadModel(*app);
            std::wstring welcome = L"Draw with the mouse (white on black), then press Recognize.\r\n"
                L"To teach the network: type a class name, press Add to dataset for several "
                L"drawings of each class (at least 2 classes), then press Train.\r\n"
                L"Files are stored in: " +
                app->baseDirectory.wstring();
            setText(app->statusText, welcome);
            return 0;
        }
        case WM_COMMAND:
        {
            onCommand(*app, LOWORD(wParam));
            return 0;
        }
        case kMessageStatus:
        {
            std::unique_ptr<std::wstring> text(reinterpret_cast<std::wstring*>(lParam));
            setText(app->statusText, *text);
            return 0;
        }
        case kMessageTrainingDone:
        {
            onTrainingDone(*app, wParam != 0);
            return 0;
        }
        case WM_DESTROY:
        {
            app->cancelRequested = true;
            if (app->trainingThread.joinable())
            {
                app->trainingThread.join();
            }
            PostQuitMessage(0);
            return 0;
        }
        default:
        {
            return DefWindowProcW(window, message, wParam, lParam);
        }
        }
    }

    void redirectToConsole(FILE* stream)
    {
        FILE* result = nullptr;
        freopen_s(&result, "CONOUT$", "w", stream);
    }

}

void attachParentConsole()
{
    if (AttachConsole(ATTACH_PARENT_PROCESS))
    {
        redirectToConsole(stdout);
        redirectToConsole(stderr);
    }
}

int runGui()
{
    FreeConsole();
    HINSTANCE instance = GetModuleHandleW(nullptr);

    WNDCLASSW canvasClass{};
    canvasClass.lpfnWndProc = canvasProc;
    canvasClass.hInstance = instance;
    canvasClass.hCursor = LoadCursorW(nullptr, IDC_CROSS);
    canvasClass.lpszClassName = kCanvasClassName;
    RegisterClassW(&canvasClass);

    WNDCLASSW windowClass{};
    windowClass.lpfnWndProc = mainProc;
    windowClass.hInstance = instance;
    windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    windowClass.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
    windowClass.lpszClassName = kWindowClassName;
    RegisterClassW(&windowClass);

    App app;
    app.baseDirectory = executableDirectory();

    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT bounds{ 0, 0, kWindowWidth, kWindowHeight };
    AdjustWindowRect(&bounds, style, FALSE);
    HWND window = CreateWindowExW(0, kWindowClassName, L"Neural network - drawing recognition", style,
        CW_USEDEFAULT, CW_USEDEFAULT, bounds.right - bounds.left,
        bounds.bottom - bounds.top, nullptr, nullptr, instance, &app);
    if (window == nullptr)
    {
        return 1;
    }
    ShowWindow(window, SW_SHOW);

    MSG message;
    while (GetMessageW(&message, nullptr, 0, 0) > 0)
    {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    return 0;
}

#else

#include <iostream>

int runGui()
{
    std::cerr << "The graphical interface is only available on Windows.\n";
    return 1;
}

void attachParentConsole()
{}

#endif