#ifndef NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_GRADIENTES_H
#define NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_GRADIENTES_H

#include "neurowork/matrix/matriz.h"
#include "neurowork/neural_network/red_neuronal.h"
#include "neurowork/trainer/perdida.h"

#include <cstddef>
#include <string>

using namespace std;

class EjecutorGradientes {
public:
    virtual ~EjecutorGradientes() = default;

    virtual double calcularGradientes(RedNeuronal& red,
                                      const Perdida& perdida,
                                      const Matriz<double>& entradasLote,
                                      const Matriz<double>& objetivosLote) = 0;

    virtual string nombre() const = 0;
    virtual size_t numeroHilos() const noexcept = 0;
};

#endif
