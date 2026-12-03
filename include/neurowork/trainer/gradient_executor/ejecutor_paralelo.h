#ifndef NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_PARALELO_H
#define NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_PARALELO_H

#include "neurowork/trainer/gradient_executor/ejecutor_gradientes.h"

#include <cstddef>

using namespace std;

class EjecutorParalelo : public EjecutorGradientes {
public:
    explicit EjecutorParalelo(size_t numHilos = 2);

    double calcularGradientes(RedNeuronal& red,
                              const Perdida& perdida,
                              const Matriz<double>& entradasLote,
                              const Matriz<double>& objetivosLote) override;

    string nombre() const override { return "Paralelo"; }
    size_t numeroHilos() const noexcept override { return numHilos_; }

private:
    size_t numHilos_;
};

#endif
