#pragma once

#include "mahalanobis.h"
#include "mlp.h"

class Models {
public:
    explicit Models(const std::filesystem::path &path);
    std::vector<Features> prepare(const Run &run) const;
    const Mlp &mlp() const { return mlp_; }
    const Mahalanobis &mahalanobis() const { return mahalanobis_; }

private:
    explicit Models(std::ifstream in);
    int baselineSamples_;
    Features median_, iqr_;
    Mahalanobis mahalanobis_;
    Mlp mlp_;
};
