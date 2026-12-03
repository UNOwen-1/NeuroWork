#ifndef NEUROWORK_TRAINER_OPTIMIZADOR_H
#define NEUROWORK_TRAINER_OPTIMIZADOR_H

#include "neurowork/neural_network/red_neuronal.h"

using namespace std;

class Optimizador {
public:
    explicit Optimizador(double tasaAprendizaje = 0.01);

    void actualizar(RedNeuronal& red) const;

    double tasaAprendizaje() const noexcept { return tasaAprendizaje_; }
    void establecerTasaAprendizaje(double tasaAprendizaje);

private:
    double tasaAprendizaje_;
};

#endif
