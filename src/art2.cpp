#include "art2.h"
#include "model_utils.h"

#include <algorithm>

namespace {

using model_detail::dot;

template <class Field>
Field normalize(Field values) {
    const auto norm = std::sqrt(dot(values.data(), values.data(), static_cast<int>(values.size())));
    #pragma omp simd
    for (int i = 0; i < static_cast<int>(values.size()); ++i)
        values[i] /= std::max(norm, 1e-12);
    return values;
}

Art2 seedArt(const std::vector<Run> &runs, const PreparedRuns &features, double vigilance) {
    Art2 art(vigilance);
    for (std::size_t i = 0; i < runs.size(); ++i) {
        if (runs[i].split == "train") {
            for (std::size_t j = 0; j < features[i].size(); j += 8)
                art.observe(features[i][j]);
        }
    }
    art.freezeReference();
    return art;
}

}

Prediction Art2::observe(const Features &features) {
    constexpr double a = 10., b = 10., c = 0.1, d = 0.7;
    constexpr double theta = 0.025, learningRate = 0.08;
    Field input{}, u{}, p{}, w{}, v{};
    for (int i = 0; i < FeatureCount; ++i) {
        input[i] = std::max(features[i], 0.);
        input[i+FeatureCount] = std::max(-features[i], 0.);
    }
    input.back() = 3.;
    const auto noiseFilter = [](double x) { return x >= theta ? x : 0.; };

    const auto settle = [&](const Field *feedback, int iterations) {
        for (int step = 0; step < iterations; ++step) {
            for (std::size_t i = 0; i < u.size(); ++i) {
                w[i] = input[i] + a*u[i];
                p[i] = u[i] + (feedback ? d*(*feedback)[i] : 0.);
            }
            const auto x = normalize(w);
            const auto q = normalize(p);
            for (std::size_t i = 0; i < u.size(); ++i)
                v[i] = noiseFilter(x[i]) + b*noiseFilter(q[i]);
            u = normalize(v);
        }
    };
    settle(nullptr, 4);

    const int size = static_cast<int>(u.size());
    const double inputNormSq = dot(u.data(), u.data(), size);
    auto winner = categories_.size();
    double bestChoice = -1., bestMatch = 0.;
    for (std::size_t j = 0; j < categories_.size(); ++j) {
        const auto &category = categories_[j];
        const double choice = dot(u.data(), category.bottomUp.data(), size);
        if (choice <= bestChoice)
            continue;


        const double cross = d*choice;
        const double feedbackNormSq = d*d*category.squaredNorm;
        const double pNorm = std::sqrt(inputNormSq + 2.*cross + feedbackNormSq);
        const double rNorm = std::sqrt((1.+c)*(1.+c)*inputNormSq
                                       + 2.*c*(1.+c)*cross + c*c*feedbackNormSq);
        const double match = std::min(rNorm/(std::sqrt(inputNormSq)+c*pNorm), 1.);

        if (match >= vigilance_) {
            winner = j;
            bestChoice = choice;
            bestMatch = match;
        }
    }

    if (winner != categories_.size()) {
        auto &category = categories_[winner];
        settle(&category.topDown, 2);
        for (std::size_t i = 0; i < u.size(); ++i) {
            const double target = u[i]/(1.-d);
            category.topDown[i] += learningRate*(target-category.topDown[i]);
            category.bottomUp[i] += learningRate*(target-category.bottomUp[i]);
        }
        category.squaredNorm = dot(category.topDown.data(), category.topDown.data(), size);
        return {static_cast<int>(winner), bestMatch, winner >= referenceSize_, false};
    }

    Field weights{};
    for (std::size_t i = 0; i < u.size(); ++i)
        weights[i] = u[i]/(1.-d);
    categories_.push_back({weights, weights, dot(weights.data(), weights.data(), size)});
    return {static_cast<int>(categories_.size()-1), 0., true, true};
}

Art2 trainArt(const std::vector<Run> &runs, const PreparedRuns &features, double &vigilance) {

    for (const double rho : {0.9995, 0.999, 0.998, 0.996, 0.994, 0.990, 0.980, 0.960}) {
        auto reference = seedArt(runs, features, rho);
        int samples = 0, alarms = 0;
        for (std::size_t i = 0; i < runs.size(); ++i) {
            if (runs[i].split != "val" || runs[i].fault != 0)
                continue;
            auto art = reference;
            for (const auto &input : features[i]) {
                ++samples;
                alarms += art.observe(input).alarm;
            }
        }
        if (!samples)
            throw std::runtime_error("No normal validation runs for ART-2");
        if (alarms <= 0.02 * samples || rho == 0.960) {
            vigilance = rho;
            return reference;
        }
    }
    throw std::runtime_error("ART-2 calibration failed");
}
