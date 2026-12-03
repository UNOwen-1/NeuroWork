#ifndef NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_SECUENCIAL_H
#define NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_SECUENCIAL_H

#include "neurowork/trainer/gradient_executor/ejecutor_gradientes.h"

using namespace std;

class EjecutorSecuencial : public EjecutorGradientes {
public:
    double calcularGradientes(RedNeuronal& red,
                              const Perdida& perdida,
                              const Matriz<double>& entradasLote,
                              const Matriz<double>& objetivosLote) override;

    string nombre() const override { return "Secuencial"; }
    size_t numeroHilos() const noexcept override { return 1; }
};

#endif
