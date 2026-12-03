#ifndef NEUROWORK_EVALUATOR_METRICAS_REGRESION_H
#define NEUROWORK_EVALUATOR_METRICAS_REGRESION_H

#include "neurowork/matrix/matriz.h"

using namespace std;

struct ResultadoRegresion {
    double mse = 0.0;
    double rmse = 0.0;
};

class MetricasRegresion {
public:
    static ResultadoRegresion evaluar(const Matriz<double>& predicciones,
                                      const Matriz<double>& objetivos);
};

#endif
