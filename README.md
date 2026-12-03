# NeuroWork

NeuroWork es un framework ligero y modular de redes neuronales densas desarrollado desde cero en C++17 sin dependencias de frameworks externos, que implementa una clase genérica `Matriz<T>` con gestión explícita de memoria dinámica, capas polimórficas (`CapaDensa` y `CapaActivacion` con ReLU y sigmoide), propagación hacia adelante, retropropagación, descenso de gradiente, serialización binaria, manejo de errores mediante excepciones propias y cálculo de gradientes secuencial y paralelo con `std::thread` para evaluar problemas de clasificación (XOR e Iris), regresión (función cuadrática) y rendimiento comparativo.

## Estructura del proyecto
```text
NeuroWork/
├── CMakeLists.txt
├── Makefile
├── README.md
├── data/
│   ├── generar_datos.py            # Script generador de los archivos CSV de prueba
│   ├── xor/xor.csv                 # Tabla de verdad XOR (4 muestras)
│   ├── iris/iris.csv               # Conjunto multiclase Iris (150 muestras)
│   ├── cuadratica/cuadratica.csv   # Muestras de y = x^2 en [-1, 1] (201 muestras)
│   └── benchmark/benchmark.csv     # Conjunto sintetico para benchmark (2048 muestras)
├── docs/
│   └── arquitectura.md
├── examples/
│   ├── classification/
│   │   ├── xor_example.cpp
│   │   └── iris_example.cpp
│   └── regression/
│       └── cuadratica_example.cpp
├── include/neurowork/
│   ├── excepciones.h
│   ├── neurowork.h
│   ├── datos/cargador_csv.h
│   ├── matrix/matriz.h
│   ├── neural_network/
│   │   ├── capa.h
│   │   ├── capa_activacion.h
│   │   ├── capa_densa.h
│   │   └── red_neuronal.h
│   ├── trainer/
│   │   ├── entrenador.h
│   │   ├── optimizador.h
│   │   ├── perdida.h
│   │   └── gradient_executor/
│   │       ├── ejecutor_gradientes.h
│   │       ├── ejecutor_paralelo.h
│   │       └── ejecutor_secuencial.h
│   ├── evaluator/
│   │   ├── evaluador.h
│   │   ├── metricas_clasificacion.h
│   │   └── metricas_regresion.h
│   └── serialization/serializador_binario.h
├── src/
│   ├── main.cpp
│   ├── datos/cargador_csv.cpp
│   ├── neural_network/
│   ├── trainer/
│   ├── evaluator/
│   └── serialization/
└── tests/
    ├── CMakeLists.txt
    ├── test_runner.h
    ├── matrix/test_matriz.cpp
    ├── neural_network/test_red_neuronal.cpp
    ├── trainer/test_entrenador.cpp
    ├── evaluator/test_evaluador.cpp
    ├── datos/test_cargador_csv.cpp
    └── serialization/test_serializador.cpp
```

## Cómo compilar

El proyecto compila desde cero en estándar C++17 con `g++ -Wall -std=c++17` sin advertencias mediante `CMakeLists.txt` o `Makefile`.

### Opción 1: CMake (recomendada)

En Linux, macOS o Windows (MSYS2 / MinGW):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

En Windows usando el generador `MinGW Makefiles` explícitamente:

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Para compilar con **AddressSanitizer** en GCC o Clang:
```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNEUROWORK_ENABLE_ASAN=ON
cmake --build build-asan
ctest --test-dir build-asan --output-on-failure
```

### Opción 2: Makefile (`g++ -Wall -std=c++17`)

En Linux/macOS/MSYS2:

```bash
make
make run-tests
```

En Windows con MinGW:

```powershell
mingw32-make
mingw32-make run-tests
```

Los binarios compilados por `Makefile` se generan en `build/make/bin/`.

## Cómo usar y ejecutar el programa

La aplicación principal `neurowork_app` debe ejecutarse desde la **raíz del repositorio** para que pueda leer las rutas por defecto dentro de `data/` (o bien indicar una ruta personalizada con `--datos`).

### Opciones de línea de comandos

```text
neurowork_app [--experimento xor|iris|cuadratica|benchmark|todos]
              [--datos RUTA] [--epocas N] [--lote N]
              [--guardar RUTA | --cargar RUTA]
```

- `--experimento <nombre>`: selecciona el modo de ejecución.
  - `xor`: carga `data/xor/xor.csv`, entrena una red `2 -> 8 (ReLU) -> 1 (Sigmoide)` con entropía cruzada binaria (`tasa = 0.5`, `semilla = 42`, `1500` épocas), imprime las predicciones para las 4 combinaciones y verifica que guardar/cargar en binario produzca diferencias $\le 10^{-6}$.
  - `iris`: carga `data/iris/iris.csv`, realiza una partición 80 % entrenamiento (120) / 20 % prueba (30) con `semilla = 42`, estandariza las características con la media y desviación del conjunto de entrenamiento, entrena una red `4 -> 16 (ReLU) -> 3 (Sigmoide)` con MSE (`tasa = 0.2`, `400` épocas, `lote = 16`) y reporta la exactitud en entrenamiento y prueba.
  - `cuadratica`: carga `data/cuadratica/cuadratica.csv` ($y = x^2$ en $[-1, 1]$), divide 80 % / 20 % con `semilla = 42`, entrena una red `1 -> 32 (ReLU) -> 16 (ReLU) -> 1` con MSE (`tasa = 0.05`, `500` épocas, `lote = 16`) y reporta MSE y RMSE en prueba.
  - `benchmark`: carga `data/benchmark/benchmark.csv` (2048 muestras, 16 entradas y 4 salidas) y mide el tiempo con `std::chrono` para ejecución secuencial y paralela con 1, 2 y 4 hilos sobre la misma arquitectura (`16 -> 128 -> 64 -> 4`), lote, épocas y semilla.
  - `todos` *(valor por defecto)*: ejecuta secuencialmente `xor`, `iris`, `cuadratica` y `benchmark`.
- `--datos <ruta>`: reemplaza el archivo CSV predeterminado del experimento elegido. Cada fila debe contener las columnas de entrada seguidas de las columnas objetivo separadas por comas, con encabezado en la primera fila.
- `--epocas <N>`: sobrescribe el número de épocas de entrenamiento.
- `--lote <N>`: sobrescribe el tamaño de mini-lote (aplica a `iris`, `cuadratica` y `benchmark`).
- `--guardar <ruta>`: tras entrenar, guarda el modelo en formato binario, lo vuelve a cargar y verifica que las salidas coincidan (solo `xor`, `iris`, `cuadratica`).
- `--cargar <ruta>`: carga un modelo guardado y lo evalua **sin reentrenar** (solo `xor`, `iris`, `cuadratica`). Debe usarse con el mismo CSV y el mismo experimento con el que se guardo; si las dimensiones no coinciden se informa un error. No se combina con `--guardar`, `--epocas` ni `--lote`.
- `--help` / `-h`: muestra el resumen de uso en consola.

Validacion de argumentos: `--epocas` y `--lote` deben ser enteros positivos (maximo 10 000 000); cualquier otro valor (`0`, `-5`, `abc`, `1.5`) termina con un mensaje de error y codigo de salida 1. El experimento `todos` usa parametros fijos y no admite opciones adicionales. Los CSV con valores no numericos, vacios, `nan` o `inf` se rechazan con `DatosInvalidos`.

### Importante al cargar un modelo

El experimento predeterminado es `todos`. Por eso, si se utiliza `--cargar` sin especificar `--experimento`, el programa intenta ejecutar `todos` y rechaza la opción: este modo ejecuta todos los experimentos con parámetros fijos y no admite `--guardar` ni `--cargar`.

Para cargar un modelo, se debe indicar explícitamente el experimento al que pertenece. Por ejemplo:

```powershell
./build/neurowork_app --experimento xor --cargar modelo_xor.nwk
```

La carga evalúa el modelo guardado **sin volver a entrenarlo**. También debe utilizarse el mismo experimento y un conjunto de datos compatible con la arquitectura del modelo.

### Ejemplo de guardar y cargar entre ejecuciones distintas

```powershell
./build/neurowork_app --experimento xor --guardar modelo_xor.nwk
./build/neurowork_app --experimento xor --cargar modelo_xor.nwk
```

### Ejecutables de ejemplo y regeneración de datos

Además de `neurowork_app`, existen ejecutables independientes por experimento:

```bash
./build/neurowork_xor
./build/neurowork_iris
./build/neurowork_cuadratica
```

Si deseas regenerar los archivos CSV de entrada desde cero:

```bash
python data/generar_datos.py
```

## Ejemplo de uso y salida

Ejecución de los tres problemas de prueba con el ejecutable compilado por CMake:

```bash
./build/neurowork_app --experimento xor
./build/neurowork_app --experimento iris
./build/neurowork_app --experimento cuadratica
```

Salida obtenida:
```text
=== Experimento XOR ===
Semilla: 42 | Epocas: 1500 | Tasa: 0.5
Perdida inicial: 0.725092 -> Perdida final: 0.000850
  (0, 0) -> pred: 0.0016 | clase: 0 | esperado: 0
  (0, 1) -> pred: 0.9993 | clase: 1 | esperado: 1
  (1, 0) -> pred: 0.9994 | clase: 1 | esperado: 1
  (1, 1) -> pred: 0.0005 | clase: 0 | esperado: 0
Exactitud XOR: 4/4 (100.00%)
Persistencia binaria verificada (diferencia maxima: 0.000e+00)
=== Experimento Iris ===
Particion: 80% entrenamiento (120) / 20% prueba (30) | Semilla: 42
Perdida inicial: 0.391841 -> Perdida final: 0.004028
Exactitud entrenamiento: 120/120 (100.00%)
Exactitud prueba:        30/30 (100.00%)

=== Experimento Regresion Cuadratica (y = x^2) ===
Semilla: 42 | Epocas: 500
Perdida inicial: 0.200400 -> Perdida final: 0.000222
MSE en prueba:  0.000342
RMSE en prueba: 0.018491
```

## Cómo correr el benchmark

Con CMake:

```bash
./build/neurowork_app --experimento benchmark
```

O con `Makefile`:

```bash
make benchmark          # Linux / macOS / MSYS2
mingw32-make benchmark  # Windows MinGW
```

También es posible variar épocas y tamaño de lote para analizar el efecto de la sincronización entre hilos:

```bash
./build/neurowork_app --experimento benchmark --epocas 15 --lote 2048
./build/neurowork_app --experimento benchmark --epocas 10 --lote 512
```

Salida obtenida con la configuración por defecto (`--epocas 15 --lote 2048` sobre `data/benchmark/benchmark.csv`):

```text
=== Benchmark Secuencial vs Paralelo ===
Muestras: 2048 | Arquitectura: 16-128-64-4 | Epocas: 15 | Lote: 2048 | Semilla: 42
Modalidad        Hilos     Tiempo (ms)         Perdida     Speedup
------------------------------------------------------------------
Secuencial           1         3079.78        0.254541        1.00
Paralelo             1         3050.73        0.254541        1.01
Paralelo             2         1818.53        0.254541        1.69
Paralelo             4         1074.27        0.254541        2.87
```

Todas las modalidades obtienen exactamente la misma pérdida (`0.254541`) porque cada hilo acumula gradientes locales sobre su partición del lote antes de combinarlos. Cuando el tamaño de lote es grande (`2048`), la ejecución paralela logra aceleraciones de `1.69x` (2 hilos) y `2.87x` (4 hilos); con lotes más pequeños donde la sincronización y clonación de capas dominan el costo por paso, la versión secuencial puede resultar más rápida.
