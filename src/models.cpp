#include "models.h"
#include "model_utils.h"

#include <algorithm>
#include <fstream>

namespace {

int readBaseline(std::istream &in) {
    std::string version;
    int sensors, baseline, layerCount;
    if (!(in >> version >> sensors >> baseline >> layerCount)
        || version != "REACTOR_MODELS_V1" || sensors != SensorCount
        || baseline <= 0 || layerCount != 4)
        throw std::runtime_error("Cannot read model export. Run MLP_A.py first.");
    return baseline;
}

Features readFeatures(std::istream &in) {
    Features values;
    model_detail::readNumbers(in, values);
    return values;
}

}

Models::Models(const std::filesystem::path &path) : Models(std::ifstream(path)) {}

Models::Models(std::ifstream in)
    : baselineSamples_(readBaseline(in)), median_(readFeatures(in)), iqr_(readFeatures(in)),
      mahalanobis_(in), mlp_(in) {
    if (std::any_of(iqr_.begin(), iqr_.end(), [](double value) { return value <= 0; }))
        throw std::runtime_error("Invalid scaler");
}

std::vector<Features> Models::prepare(const Run &run) const {
    std::vector<Features> result;
    result.reserve(run.samples.size());
    Sensors sums{};
    int count = 0;
    for (const auto &sample : run.samples) {
        if (count < baselineSamples_) {
            ++count;
            for (int i = 0; i < SensorCount; ++i)
                sums[i] += sample.sensors[i];
        }
        Features features{};
        for (int i = 0; i < SensorCount; ++i) {
            features[i] = sample.sensors[i];
            features[i+SensorCount] = sample.sensors[i] - sums[i]/count;
        }
        for (int i = 0; i < FeatureCount; ++i)
            features[i] = (features[i]-median_[i])/iqr_[i];
        result.push_back(features);
    }
    return result;
}
