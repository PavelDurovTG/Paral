#pragma once

#include "core.h"
#include <iosfwd>

class Mlp {
public:
    explicit Mlp(std::istream &in);
    Prediction predict(const Features &features) const;

private:
    struct Layer {
        int inputs;
        int outputs;
        std::vector<double> weights;
        std::vector<double> bias;
    };

    std::vector<Layer> layers_;
};
