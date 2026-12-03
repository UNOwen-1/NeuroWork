#include "neurowork/trainer/entrenador.h"

#include "neurowork/excepciones.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>

using namespace std;

Entrenador::Entrenador(Perdida perdida,
                       Optimizador optimizador,
                       unique_ptr<EjecutorGradientes> ejecutor)
    : perdida_(perdida), optimizador_(optimizador), ejecutor_(move(ejecutor)) {
    if (!ejecutor_) {
        throw DatosInvalidos("Entrenador requiere un EjecutorGradientes valido.");
    }
}

ResultadoEntrenamiento Entrenador::entrenar(RedNeuronal& red,
                                            const Matriz<double>& entradas,
                                            const Matriz<double>& objetivos,
                                            const ConfiguracionEntrenamiento& configuracion) {
    if (entradas.vacia() || entradas.filas() != objetivos.filas()) {
        throw DimensionesInvalidas("Las entradas y objetivos de entrenamiento deben tener la misma cantidad de muestras.");
    }
    if (configuracion.epocas == 0 || configuracion.tamanoLote == 0) {
        throw DatosInvalidos("Las epocas y el tamano de lote deben ser mayores que cero.");
    }

    const size_t numMuestras = entradas.filas();
    vector<size_t> indices(numMuestras);
    iota(indices.begin(), indices.end(), 0);

    ResultadoEntrenamiento resultado;
    resultado.historialPerdida.reserve(configuracion.epocas);

    const auto inicio = chrono::steady_clock::now();

    for (size_t epoca = 0; epoca < configuracion.epocas; ++epoca) {
        if (configuracion.mezclar) {
            mt19937 generador(configuracion.semilla + static_cast<uint32_t>(epoca));
            shuffle(indices.begin(), indices.end(), generador);
        }

        double perdidaAcumulada = 0.0;
        for (size_t offset = 0; offset < numMuestras; offset += configuracion.tamanoLote) {
            const size_t fin = min(offset + configuracion.tamanoLote, numMuestras);
            const size_t tamLote = fin - offset;

            Matriz<double> loteX(tamLote, entradas.columnas(), 0.0);
            Matriz<double> loteY(tamLote, objetivos.columnas(), 0.0);
            for (size_t i = 0; i < tamLote; ++i) {
                const size_t idx = indices[offset + i];
                for (size_t j = 0; j < entradas.columnas(); ++j) {
                    loteX(i, j) = entradas(idx, j);
                }
                for (size_t j = 0; j < objetivos.columnas(); ++j) {
                    loteY(i, j) = objetivos(idx, j);
                }
            }

            const double perdidaLote = ejecutor_->calcularGradientes(red, perdida_, loteX, loteY);
            optimizador_.actualizar(red);
            perdidaAcumulada += perdidaLote * static_cast<double>(tamLote);
        }

        resultado.historialPerdida.push_back(perdidaAcumulada / static_cast<double>(numMuestras));
    }

    const auto fin = chrono::steady_clock::now();
    resultado.tiempoTotalMs = chrono::duration<double, milli>(fin - inicio).count();

    return resultado;
}
