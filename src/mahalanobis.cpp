#include "mahalanobis.h"
#include "model_utils.h"

#include <algorithm>

using model_detail::dot;
using model_detail::number;
using model_detail::readNumbers;

Mahalanobis::Mahalanobis(std::istream &in) {
    readNumbers(in, mean_);
    for (auto &row : precision_)
        readNumbers(in, row);
    threshold_ = number(in);
    if (threshold_ <= 0)
        throw std::runtime_error("Invalid Mahalanobis threshold");
}

Prediction Mahalanobis::predict(const Features &features) const {
    Features delta{};
    for (int i = 0; i < FeatureCount; ++i)
        delta[i] = features[i]-mean_[i];
    double squared = 0.;
    for (int i = 0; i < FeatureCount; ++i)
        squared += delta[i]*dot(precision_[i].data(), delta.data(), FeatureCount);
    const double score = std::sqrt(std::max(squared, 0.));
    return {0, score, score > threshold_, false};
}
