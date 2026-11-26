#ifndef NEUROWORK_EVALUATOR_METRICAS_CLASIFICACION_HPP
#define NEUROWORK_EVALUATOR_METRICAS_CLASIFICACION_HPP

#include "neurowork/matrix/matriz.hpp"

#include <cstddef>

namespace neurowork {

struct ResultadoClasificacion {
    double exactitud = 0.0;
    std::size_t aciertos = 0;
    std::size_t total = 0;
};

/**
 * @brief Métricas de evaluación para problemas de clasificación binaria y multiclase.
 */
class MetricasClasificacion {
public:
    static ResultadoClasificacion evaluarBinaria(const Matriz<double>& predicciones,
                                                   const Matriz<double>& objetivos,
                                                   double umbral = 0.5);

    static ResultadoClasificacion evaluarMulticlase(const Matriz<double>& predicciones,
                                                      const Matriz<double>& objetivos);
};

}  // namespace neurowork

#endif  // NEUROWORK_EVALUATOR_METRICAS_CLASIFICACION_HPP
