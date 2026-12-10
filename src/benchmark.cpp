#include "metrics.h"

#include <exception>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Команда запуска — reactor_benchmark DATA.sqlite MODELS.txt\n";
        return 2;
    }
    try {
        const auto runs = loadRuns(std::filesystem::u8path(argv[1]));
        const Models models(std::filesystem::u8path(argv[2]));
        PreparedRuns features;
        for (const auto &run : runs)
            features.push_back(models.prepare(run));
        double vigilance;
        const auto art = trainArt(runs, features, vigilance);
        evaluate(runs, features, models, art, vigilance, std::cout);
    } catch (const std::exception &error) {
        std::cerr << "Ошибка тестирования — " << error.what() << '\n';
        return 1;
    }
}
