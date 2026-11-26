#include "neurowork/evaluator/metricas_regresion.hpp"

#include "neurowork/excepciones.hpp"

#include <cmath>

namespace neurowork {

ResultadoRegresion MetricasRegresion::evaluar(const Matriz<double>& predicciones,
                                               const Matriz<double>& objetivos) {
    if (predicciones.vacia() ||
        predicciones.filas() != objetivos.filas() ||
        predicciones.columnas() != objetivos.columnas()) {
        throw DimensionesInvalidas("Las dimensiones de predicciones y objetivos en regresión deben coincidir.");
    }

    double sumaCuadrados = 0.0;
    const std::size_t n = predicciones.tamano();
    for (std::size_t i = 0; i < predicciones.filas(); ++i) {
        for (std::size_t j = 0; j < predicciones.columnas(); ++j) {
            const double diff = predicciones(i, j) - objetivos(i, j);
            sumaCuadrados += diff * diff;
        }
    }

    ResultadoRegresion resultado;
    resultado.mse = sumaCuadrados / static_cast<double>(n);
    resultado.rmse = std::sqrt(resultado.mse);
    return resultado;
}

}  // namespace neurowork
