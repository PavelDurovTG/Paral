#pragma once

#include "core.h"
#include <iosfwd>

class Mahalanobis {
public:
    explicit Mahalanobis(std::istream &in);
    Prediction predict(const Features &features) const;
    double threshold() const { return threshold_; }

private:
    Features mean_;
    std::array<Features, FeatureCount> precision_;
    double threshold_;
};
