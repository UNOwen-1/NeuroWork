cmake_minimum_required(VERSION 3.16)

project(NeuroWork
    VERSION 0.1.0
    DESCRIPTION "Framework ligero de redes neuronales en C++"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEUROWORK_BUILD_TESTS "Compilar las pruebas unitarias" ON)
option(NEUROWORK_BUILD_EXAMPLES "Compilar los ejemplos de clasificacion y regresion" ON)
option(NEUROWORK_ENABLE_ASAN "Habilitar AddressSanitizer en compiladores compatibles" OFF)

find_package(Threads REQUIRED)

set(NEUROWORK_SOURCES
    src/datos/cargador_csv.cpp
    src/neural_network/capa_densa.cpp
    src/neural_network/capa_activacion.cpp
    src/neural_network/red_neuronal.cpp
    src/trainer/perdida.cpp
    src/trainer/optimizador.cpp
    src/trainer/ejecutor_secuencial.cpp
    src/trainer/ejecutor_paralelo.cpp
    src/trainer/entrenador.cpp
    src/evaluator/metricas_clasificacion.cpp
    src/evaluator/metricas_regresion.cpp
    src/evaluator/evaluador.cpp
    src/serialization/serializador_binario.cpp
)

add_library(neurowork STATIC ${NEUROWORK_SOURCES})
add_library(neurowork::neurowork ALIAS neurowork)

target_include_directories(neurowork
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(neurowork
    PUBLIC
        Threads::Threads
)

if(MSVC)
    target_compile_options(neurowork PUBLIC /W4)
else()
    target_compile_options(neurowork PUBLIC -Wall -Wextra -Wpedantic)
    if(NEUROWORK_ENABLE_ASAN)
        target_compile_options(neurowork PUBLIC -fsanitize=address -fno-omit-frame-pointer)
        target_link_options(neurowork PUBLIC -fsanitize=address)
    endif()
endif()

add_executable(neurowork_app src/main.cpp)
target_link_libraries(neurowork_app PRIVATE neurowork)

if(NEUROWORK_BUILD_EXAMPLES)
    add_executable(neurowork_xor examples/classification/xor_example.cpp)
    target_link_libraries(neurowork_xor PRIVATE neurowork)

    add_executable(neurowork_iris examples/classification/iris_example.cpp)
    target_link_libraries(neurowork_iris PRIVATE neurowork)

    add_executable(neurowork_cuadratica examples/regression/cuadratica_example.cpp)
    target_link_libraries(neurowork_cuadratica PRIVATE neurowork)
endif()

if(NEUROWORK_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
