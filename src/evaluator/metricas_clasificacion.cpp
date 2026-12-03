#include "neurowork/evaluator/metricas_clasificacion.h"

#include "neurowork/excepciones.h"

using namespace std;

ResultadoClasificacion MetricasClasificacion::evaluarBinaria(const Matriz<double>& predicciones,
                                                               const Matriz<double>& objetivos,
                                                               double umbral) {
    if (predicciones.vacia() ||
        predicciones.filas() != objetivos.filas() ||
        predicciones.columnas() != 1 ||
        objetivos.columnas() != 1) {
        throw DimensionesInvalidas("Clasificacion binaria requiere matrices (N x 1) no vacias.");
    }

    ResultadoClasificacion resultado;
    resultado.total = predicciones.filas();
    for (size_t i = 0; i < predicciones.filas(); ++i) {
        const int clasePred = predicciones(i, 0) >= umbral ? 1 : 0;
        const int claseReal = objetivos(i, 0) >= umbral ? 1 : 0;
        if (clasePred == claseReal) {
            ++resultado.aciertos;
        }
    }
    resultado.exactitud = static_cast<double>(resultado.aciertos) / static_cast<double>(resultado.total);
    return resultado;
}

ResultadoClasificacion MetricasClasificacion::evaluarMulticlase(const Matriz<double>& predicciones,
                                                                  const Matriz<double>& objetivos) {
    if (predicciones.vacia() ||
        predicciones.filas() != objetivos.filas() ||
        predicciones.columnas() != objetivos.columnas()) {
        throw DimensionesInvalidas("Clasificacion multiclase requiere dimensiones identicas no vacias.");
    }

    ResultadoClasificacion resultado;
    resultado.total = predicciones.filas();

    for (size_t i = 0; i < predicciones.filas(); ++i) {
        size_t mejorPred = 0;
        size_t mejorReal = 0;
        for (size_t j = 1; j < predicciones.columnas(); ++j) {
            if (predicciones(i, j) > predicciones(i, mejorPred)) {
                mejorPred = j;
            }
            if (objetivos(i, j) > objetivos(i, mejorReal)) {
                mejorReal = j;
            }
        }
        if (mejorPred == mejorReal) {
            ++resultado.aciertos;
        }
    }

    resultado.exactitud = static_cast<double>(resultado.aciertos) / static_cast<double>(resultado.total);
    return resultado;
}
