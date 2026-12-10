#include "metrics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <omp.h>

namespace {

using Clock = std::chrono::steady_clock;

struct Result {
    std::vector<Prediction> values;
    double seconds = 0.;
};

struct Batch {
    std::vector<Result> results;
    double seconds;
    int threads;
};

Batch analyze(const std::vector<int> &indices, const PreparedRuns &features,
              const Models &models, const Art2 &reference, int threads) {
    Batch batch{std::vector<Result>(indices.size()*ModelCount), 0., 1};
    const auto start = Clock::now();
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        batch.threads = omp_get_num_threads();

        #pragma omp for schedule(dynamic)
        for (int job = 0; job < static_cast<int>(batch.results.size()); ++job) {
            const auto &input = features[indices[job / ModelCount]];
            auto &result = batch.results[job];
            result.values.reserve(input.size());
            const auto begin = Clock::now();
            switch (job % ModelCount) {
            case 0:
                for (const auto &sample : input)
                    result.values.push_back(models.mlp().predict(sample));
                break;
            case 1: {
                auto art = reference;
                for (const auto &sample : input)
                    result.values.push_back(art.observe(sample));
                break;
            }
            case 2:
                for (const auto &sample : input)
                    result.values.push_back(models.mahalanobis().predict(sample));
                break;
            }
            result.seconds = std::chrono::duration<double>(Clock::now()-begin).count();
        }
    }
    batch.seconds = std::chrono::duration<double>(Clock::now()-start).count();
    return batch;
}

void checkEqual(const Batch &serial, const Batch &parallel) {
    for (std::size_t j = 0; j < serial.results.size(); ++j) {
        const auto &a = serial.results[j].values;
        const auto &b = parallel.results[j].values;
        if (a.size() != b.size())
            throw std::runtime_error("Размеры последовательной и параллельной выборок различаются");
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double tolerance = 1e-12 * std::max(1., std::abs(a[i].score));
            if (a[i].id != b[i].id || a[i].alarm != b[i].alarm ||
                a[i].created != b[i].created || !(std::abs(a[i].score-b[i].score) <= tolerance))
                throw std::runtime_error("Результаты OpenMP различаются. Задание "
                                         + std::to_string(j) + ", отсчёт " + std::to_string(i));
        }
    }
}

double median(std::array<double, 5> times) {
    std::sort(times.begin(), times.end());
    return times[times.size()/2];
}

struct Counts {
    int samples = 0;
    int alarms = 0;
};

void printRate(std::ostream &out, const Counts &counts) {
    if (counts.samples)
        out << 100. * counts.alarms / counts.samples << "%";
    else
        out << "нет данных";
}

}

void evaluate(const std::vector<Run> &runs, const PreparedRuns &features,
              const Models &models, const Art2 &reference, double vigilance, std::ostream &out) {
    std::vector<int> indices;
    for (int i = 0; i < static_cast<int>(runs.size()); ++i)
        if (runs[i].split == "test")
            indices.push_back(i);
    if (indices.empty())
        throw std::runtime_error("В базе нет тестовых прогонов");

    const int threads = std::min(ModelCount, omp_get_max_threads());
    const auto serial = analyze(indices, features, models, reference, 1);
    const auto parallel = analyze(indices, features, models, reference, threads);
    checkEqual(serial, parallel);
    std::array<double, 5> oneThread{}, manyThreads{};
    for (std::size_t i = 0; i < oneThread.size(); ++i) {
        oneThread[i] = analyze(indices, features, models, reference, 1).seconds;
        manyThreads[i] = analyze(indices, features, models, reference, threads).seconds;
    }
    const double t1 = median(oneThread), tp = median(manyThreads);
    out << "Порог бдительности ART-2 — " << vigilance
        << ", начальных категорий — " << reference.categoryCount() << "\n"
        << "Порог Махаланобиса — " << models.mahalanobis().threshold() << "\n"
        << "Тестовых прогонов — " << indices.size() << "\n\n"
        << std::fixed << std::setprecision(3)
        << "OpenMP, медиана пяти замеров после прогрева\n"
        << "Время на одном потоке — " << t1*1000 << " мс\n"
        << "Время при числе потоков " << parallel.threads << " — " << tp*1000 << " мс\n"
        << "Коэффициент ускорения — " << t1/tp << "\n"
        << "Решения совпали, разница в оценках в пределах допуска.\n\n"
        << "Модель | Ложные тревоги | Тревоги при известных сбоях | "
           "Тревоги при скрытом сбое | мкс/отсчёт\n";

    constexpr std::array names{"MLP", "ART-2", "Махаланобис"};
    for (int m = 0; m < ModelCount; ++m) {
        Counts normal, known, unknown;
        int correct = 0;
        int unknownRuns = 0, detectedUnknownRuns = 0;
        double delaySum = 0.;
        double seconds = 0.;
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto &samples = runs[indices[i]].samples;
            const auto &result = serial.results[i*ModelCount+m];
            seconds += result.seconds;
            double unknownStart = -1.;
            bool detected = false;
            for (std::size_t j = 0; j < samples.size(); ++j) {
                const int label = samples[j].label;
                auto &counts = label == 0 ? normal : label == KnownClasses ? unknown : known;
                ++counts.samples;
                counts.alarms += result.values[j].alarm;
                correct += result.values[j].id == label && label < KnownClasses;
                if (label == KnownClasses) {
                    if (unknownStart < 0.)
                        unknownStart = samples[j].minute;
                    if (!detected && result.values[j].alarm) {
                        detected = true;
                        delaySum += samples[j].minute-unknownStart;
                    }
                }
            }
            unknownRuns += unknownStart >= 0.;
            detectedUnknownRuns += detected;
        }
        out << names[m] << " | ";
        printRate(out, normal);
        out << " | ";
        printRate(out, known);
        out << " | ";
        printRate(out, unknown);
        out << " | " << seconds*1e6/(normal.samples+known.samples+unknown.samples) << "\n";
        out << "  Прогонов со скрытым сбоем, где была тревога — "
            << detectedUnknownRuns << "/" << unknownRuns;
        if (detectedUnknownRuns)
            out << ", средняя задержка — " << delaySum/detectedUnknownRuns << " мин по времени процесса";
        out << "\n";
        if (m == 0)
            out << "Точность MLP на норме и известных сбоях — "
                << 100.*correct/(normal.samples+known.samples) << "%\n";
    }
    out << "\nДоля тревог при сбое считается по отсчётам с момента его начала.\n"
        << "При скрытом сбое тревога MLP означает выбор одного из известных классов.\n"
        << "ART-2 подаёт тревогу для категорий, добавленных во время прогона.\n";
}
