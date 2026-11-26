# NeuroWork

**Framework ligero de redes neuronales en C++** (`COM 0060 · Programación Avanzada`)  
Autor: **Juan Pablo De Lira Medina**  
Repositorio: `https://github.com/UNOwen-1/NeuroWork.git`

## Descripción

NeuroWork es un framework modular y extensible de redes neuronales densas escrito desde cero en C++17, sin dependencias de frameworks externos. Permite construir, entrenar, evaluar y guardar modelos para problemas de clasificación (XOR, Iris) y regresión (función cuadrática), con ejecución secuencial y paralela del cálculo de gradientes.

## Estructura del proyecto

```text
NeuroWork/
├── CMakeLists.txt
├── README.md
├── data/
│   └── iris/                  # Archivos de entrada para el experimento Iris
├── docs/
│   └── arquitectura.md        # Arquitectura preliminar y criterios de aceptación
├── examples/
│   ├── classification/        # Ejemplos XOR e Iris
│   └── regression/            # Ejemplo de función cuadrática
├── include/neurowork/
│   ├── excepciones.hpp        # Jerarquía NeuroWorkError
│   ├── neurowork.hpp          # Encabezado general
│   ├── matrix/                # Matriz<T> con gestión dinámica (regla de tres)
│   ├── neural_network/        # Capa, CapaDensa, CapaActivacion, RedNeuronal
│   ├── trainer/               # Entrenador, Perdida, Optimizador, EjecutorGradientes
│   ├── evaluator/             # Evaluador, MetricasClasificacion, MetricasRegresion
│   └── serialization/         # SerializadorBinario
├── src/
│   ├── main.cpp               # Aplicación de consola principal
│   ├── neural_network/
│   ├── trainer/
│   ├── evaluator/
│   └── serialization/
└── tests/
    ├── test_runner.hpp
    ├── matrix/
    ├── neural_network/
    ├── trainer/
    └── evaluator/
```

## Compilación y pruebas con CMake

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Para habilitar AddressSanitizer (en compiladores GCC/Clang compatibles):

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNEUROWORK_ENABLE_ASAN=ON
cmake --build build-asan
ctest --test-dir build-asan --output-on-failure
```

## Ejecución de la aplicación y ejemplos

```bash
./build/neurowork_app --experimento xor
./build/neurowork_xor
./build/neurowork_iris
./build/neurowork_cuadratica
```
