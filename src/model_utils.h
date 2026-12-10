#pragma once

#include <cmath>
#include <istream>
#include <stdexcept>

namespace model_detail {

inline double number(std::istream &in) {
    double value;
    if (!(in >> value) || !std::isfinite(value))
        throw std::runtime_error("Invalid model parameters");
    return value;
}

template <class Range>
void readNumbers(std::istream &in, Range &values) {
    for (double &value : values)
        value = number(in);
}

inline double dot(const double *a, const double *b, int size) {
    double sum = 0.;
    #pragma omp simd reduction(+:sum)
    for (int i = 0; i < size; ++i)
        sum += a[i]*b[i];
    return sum;
}

}
