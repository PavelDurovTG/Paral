#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>

constexpr int SensorCount = 8;
constexpr int FeatureCount = 2 * SensorCount;
constexpr int KnownClasses = 4;
constexpr int ModelCount = 3;

using Sensors = std::array<double, SensorCount>;
using Features = std::array<double, FeatureCount>;

inline constexpr std::array SensorNames{
    "temperature_reactor_c", "temperature_coolant_c", "pressure_bar",
    "delta_pressure_bar", "flow_in_m3_min", "flow_out_m3_min",
    "concentration_b_kmol_m3", "level_m"
};

struct Sample {
    double minute;
    Sensors sensors;
    int label;
};

struct Run {
    int id;
    std::string split;
    int fault;
    std::vector<Sample> samples;
};

std::vector<Run> loadRuns(const std::filesystem::path &path);

struct Prediction {
    int id = 0;
    double score = 0;
    bool alarm = false;
    bool created = false;
};

using PreparedRuns = std::vector<std::vector<Features>>;
