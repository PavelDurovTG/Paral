#pragma once

#include "art2.h"
#include "models.h"

void evaluate(const std::vector<Run> &runs, const PreparedRuns &features,
              const Models &models, const Art2 &reference, double vigilance, std::ostream &out);
