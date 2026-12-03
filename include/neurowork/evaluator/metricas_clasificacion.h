#ifndef NEUROWORK_EVALUATOR_METRICAS_CLASIFICACION_H
#define NEUROWORK_EVALUATOR_METRICAS_CLASIFICACION_H

#include "neurowork/matrix/matriz.h"

#include <cstddef>

using namespace std;

struct ResultadoClasificacion {
    double exactitud = 0.0;
    size_t aciertos = 0;
    size_t total = 0;
};

class MetricasClasificacion {
public:
    static ResultadoClasificacion evaluarBinaria(const Matriz<double>& predicciones,
                                                   const Matriz<double>& objetivos,
                                                   double umbral = 0.5);

    static ResultadoClasificacion evaluarMulticlase(const Matriz<double>& predicciones,
                                                      const Matriz<double>& objetivos);
};

#endif
