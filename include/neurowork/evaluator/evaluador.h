#ifndef NEUROWORK_EVALUATOR_EVALUADOR_H
#define NEUROWORK_EVALUATOR_EVALUADOR_H

#include "neurowork/evaluator/metricas_clasificacion.h"
#include "neurowork/evaluator/metricas_regresion.h"
#include "neurowork/matrix/matriz.h"
#include "neurowork/neural_network/red_neuronal.h"

using namespace std;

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

#endif
