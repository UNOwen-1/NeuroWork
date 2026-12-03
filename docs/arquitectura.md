# Arquitectura y Plan del Proyecto

## Módulos principales

- **Datos (`CargadorCSV`)**: Lectura de archivos CSV, partición determinista entrenamiento/prueba y estandarización z-score (`include/neurowork/datos/cargador_csv.h`).
- **Matriz (`Matriz<T>`)**: Contenedor genérico con memoria dinámica (`new[]` / `delete[]`), regla de tres y operadores `+`, `+=`, `*` y `<<` (`include/neurowork/matrix/matriz.h`).
- **Excepciones (`NeuroWorkError`)**: Jerarquía compuesta por `DimensionesInvalidas`, `DatosInvalidos` y `ArchivoModeloInvalido` (`include/neurowork/excepciones.h`).
- **Red neuronal (`RedNeuronal`)**: Compuesta por `vector<unique_ptr<Capa>>`, con `Capa` (abstracta), `CapaDensa` y `CapaActivacion` (ReLU y Sigmoide) (`include/neurowork/neural_network/`).
- **Entrenamiento (`Entrenador`)**: Coordina `Perdida`, `Optimizador` y `EjecutorGradientes` (`EjecutorSecuencial` y `EjecutorParalelo` para 1, 2 y 4 hilos) (`include/neurowork/trainer/`).
- **Evaluación (`Evaluador`)**: Métricas de clasificación (`MetricasClasificacion`) y regresión (`MetricasRegresion`) (`include/neurowork/evaluator/`).
- **Serialización (`SerializadorBinario`)**: Persistencia binaria de arquitectura, dimensiones, pesos y sesgos con validación de versión (`include/neurowork/serialization/serializador_binario.h`).

## Criterios de aceptación

1. **XOR**: Al menos 4/4 entradas clasificadas correctamente con semilla y parámetros documentados.
2. **Iris**: Exactitud de al menos 85 % en conjunto de prueba separado.
3. **Regresión cuadrática**: Alcanzar un MSE menor o igual a `0.01`.
4. **Serialización**: Modelo guardado y cargado produce salidas equivalentes (tolerancia absoluta <= 1e-6).
5. **Memoria y errores**: Cero errores en AddressSanitizer y excepciones controladas ante entradas/archivos inválidos.
6. **Benchmark**: Reporte de tiempos secuencial/paralelo y speedup para 1, 2 y 4 hilos.
7. **Compilación**: Compilación desde cero con `CMakeLists.txt` o `Makefile` (`g++ -Wall -std=c++17`) sin advertencias.
