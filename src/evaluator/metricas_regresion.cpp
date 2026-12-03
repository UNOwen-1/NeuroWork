#include "neurowork/evaluator/metricas_regresion.h"

#include "neurowork/excepciones.h"

#include <cmath>

using namespace std;

ResultadoRegresion MetricasRegresion::evaluar(const Matriz<double>& predicciones,
                                               const Matriz<double>& objetivos) {
    if (predicciones.vacia() ||
        predicciones.filas() != objetivos.filas() ||
        predicciones.columnas() != objetivos.columnas()) {
        throw DimensionesInvalidas("Las dimensiones de predicciones y objetivos en regresion deben coincidir.");
    }

    double sumaCuadrados = 0.0;
    const size_t n = predicciones.tamano();
    for (size_t i = 0; i < predicciones.filas(); ++i) {
        for (size_t j = 0; j < predicciones.columnas(); ++j) {
            const double diff = predicciones(i, j) - objetivos(i, j);
            sumaCuadrados += diff * diff;
        }
    }

    ResultadoRegresion resultado;
    resultado.mse = sumaCuadrados / static_cast<double>(n);
    resultado.rmse = sqrt(resultado.mse);
    return resultado;
}
