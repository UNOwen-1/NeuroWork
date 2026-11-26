#ifndef NEUROWORK_EVALUATOR_EVALUADOR_HPP
#define NEUROWORK_EVALUATOR_EVALUADOR_HPP

#include "neurowork/evaluator/metricas_clasificacion.hpp"
#include "neurowork/evaluator/metricas_regresion.hpp"
#include "neurowork/matrix/matriz.hpp"
#include "neurowork/neural_network/red_neuronal.hpp"

namespace neurowork {

/**
 * @brief Evalúa un modelo entrenado sobre conjuntos de prueba de clasificación o regresión.
 */
class Evaluador {
public:
    static ResultadoClasificacion evaluarClasificacionBinaria(RedNeuronal& red,
                                                              const Matriz<double>& entradas,
                                                              const Matriz<double>& objetivos,
                                                              double umbral = 0.5);

    static ResultadoClasificacion evaluarClasificacionMulticlase(RedNeuronal& red,
                                                                 const Matriz<double>& entradas,
                                                                 const Matriz<double>& objetivos);

    static ResultadoRegresion evaluarRegresion(RedNeuronal& red,
                                               const Matriz<double>& entradas,
                                               const Matriz<double>& objetivos);
};

}  // namespace neurowork

#endif  // NEUROWORK_EVALUATOR_EVALUADOR_HPP
