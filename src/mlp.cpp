#include "mlp.h"
#include "model_utils.h"

#include <algorithm>
#include <utility>

using model_detail::dot;
using model_detail::readNumbers;

Mlp::Mlp(std::istream &in) {
    int inputs = FeatureCount;
    for (const int outputs : {64, 32, 16, KnownClasses}) {
        int actualInputs, actualOutputs;
        if (!(in >> actualInputs >> actualOutputs) || actualInputs != inputs || actualOutputs != outputs)
            throw std::runtime_error("Invalid MLP layer dimensions");
        Layer layer{inputs, outputs, std::vector<double>(inputs*outputs), std::vector<double>(outputs)};
        readNumbers(in, layer.weights);
        readNumbers(in, layer.bias);
        layers_.push_back(std::move(layer));
        inputs = outputs;
    }
}

Prediction Mlp::predict(const Features &features) const {
    std::array<double, 64> a{}, b{};
    std::copy(features.begin(), features.end(), a.begin());
    for (const auto &layer : layers_) {
        for (int j = 0; j < layer.outputs; ++j) {
            const double value = layer.bias[j] + dot(a.data(), layer.weights.data()+j*layer.inputs,
                                                     layer.inputs);
            b[j] = &layer == &layers_.back() ? value : std::max(value, 0.);
        }
        a.swap(b);
    }
    const auto best = std::max_element(a.begin(), a.begin()+KnownClasses);
    double sum = 0.;
    for (int i = 0; i < KnownClasses; ++i)
        sum += std::exp(a[i]-*best);
    const int id = static_cast<int>(best-a.begin());
    return {id, 1./sum, id != 0, false};
}
