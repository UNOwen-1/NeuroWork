#include "neurowork/evaluator/evaluador.hpp"

namespace neurowork {

ResultadoClasificacion Evaluador::evaluarClasificacionBinaria(RedNeuronal& red,
                                                              const Matriz<double>& entradas,
                                                              const Matriz<double>& objetivos,
                                                              double umbral) {
    const Matriz<double> predicciones = red.propagar(entradas);
    return MetricasClasificacion::evaluarBinaria(predicciones, objetivos, umbral);
}

ResultadoClasificacion Evaluador::evaluarClasificacionMulticlase(RedNeuronal& red,
                                                                 const Matriz<double>& entradas,
                                                                 const Matriz<double>& objetivos) {
    const Matriz<double> predicciones = red.propagar(entradas);
    return MetricasClasificacion::evaluarMulticlase(predicciones, objetivos);
}

ResultadoRegresion Evaluador::evaluarRegresion(RedNeuronal& red,
                                               const Matriz<double>& entradas,
                                               const Matriz<double>& objetivos) {
    const Matriz<double> predicciones = red.propagar(entradas);
    return MetricasRegresion::evaluar(predicciones, objetivos);
}

}  // namespace neurowork
