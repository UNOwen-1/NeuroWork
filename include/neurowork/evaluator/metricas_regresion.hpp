#ifndef NEUROWORK_EVALUATOR_METRICAS_REGRESION_HPP
#define NEUROWORK_EVALUATOR_METRICAS_REGRESION_HPP

#include "neurowork/matrix/matriz.hpp"

namespace neurowork {

struct ResultadoRegresion {
    double mse = 0.0;
    double rmse = 0.0;
};

/**
 * @brief Métricas de evaluación para problemas de regresión numérica.
 */
class MetricasRegresion {
public:
    static ResultadoRegresion evaluar(const Matriz<double>& predicciones,
                                      const Matriz<double>& objetivos);
};

}  // namespace neurowork

#endif  // NEUROWORK_EVALUATOR_METRICAS_REGRESION_HPP
