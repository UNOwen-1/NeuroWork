#include "neurowork/evaluator/metricas_clasificacion.hpp"

#include "neurowork/excepciones.hpp"

namespace neurowork {

ResultadoClasificacion MetricasClasificacion::evaluarBinaria(const Matriz<double>& predicciones,
                                                               const Matriz<double>& objetivos,
                                                               double umbral) {
    if (predicciones.vacia() ||
        predicciones.filas() != objetivos.filas() ||
        predicciones.columnas() != 1 ||
        objetivos.columnas() != 1) {
        throw DimensionesInvalidas("Clasificación binaria requiere matrices (N x 1) no vacías.");
    }

    ResultadoClasificacion resultado;
    resultado.total = predicciones.filas();
    for (std::size_t i = 0; i < predicciones.filas(); ++i) {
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
        throw DimensionesInvalidas("Clasificación multiclase requiere dimensiones idénticas no vacías.");
    }

    ResultadoClasificacion resultado;
    resultado.total = predicciones.filas();

    // TODO(Semana 2): Comparar argmax por fila entre predicciones y objetivos one-hot.
    resultado.aciertos = 0;
    resultado.exactitud = 0.0;
    return resultado;
}

}  // namespace neurowork
