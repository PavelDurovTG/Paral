cmake_minimum_required(VERSION 3.18)
project(ReactorDiagnostics LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MSVC)
    add_compile_options(/utf-8)
endif()
find_package(OpenMP REQUIRED)
find_package(SQLite3 REQUIRED)

add_library(reactor_core
    src/core.cpp
    src/models.cpp
    src/mlp.cpp
    src/art2.cpp
    src/mahalanobis.cpp
    src/metrics.cpp
)
target_link_libraries(reactor_core PUBLIC OpenMP::OpenMP_CXX SQLite::SQLite3)

add_executable(reactor_benchmark src/benchmark.cpp)
target_link_libraries(reactor_benchmark PRIVATE reactor_core)

option(REACTOR_GUI "Build the Qt Widgets application" ON)
if(REACTOR_GUI)
    find_package(Qt6 REQUIRED COMPONENTS Widgets Concurrent)
    add_executable(reactor_gui src/main.cpp)
    target_link_libraries(reactor_gui PRIVATE reactor_core Qt6::Widgets Qt6::Concurrent)
endif()
