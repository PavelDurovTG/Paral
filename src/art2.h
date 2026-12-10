#pragma once

#include "core.h"

class Art2 {
public:
    explicit Art2(double vigilance) : vigilance_(vigilance) {}
    Prediction observe(const Features &features);
    void freezeReference() { referenceSize_ = categories_.size(); }
    std::size_t categoryCount() const { return categories_.size(); }

private:

    using Field = std::array<double, 2 * FeatureCount + 1>;
    struct Category {
        Field bottomUp;
        Field topDown;
        double squaredNorm;
    };
    double vigilance_;
    std::size_t referenceSize_ = 0;
    std::vector<Category> categories_;
};

Art2 trainArt(const std::vector<Run> &runs, const PreparedRuns &features, double &vigilance);
