#ifndef NEUROWORK_TRAINER_PERDIDA_H
#define NEUROWORK_TRAINER_PERDIDA_H

#include "neurowork/matrix/matriz.h"

using namespace std;

enum class TipoPerdida {
    MSE,
    EntropiaCruzadaBinaria
};

class Perdida {
public:
    explicit Perdida(TipoPerdida tipo = TipoPerdida::MSE);

    double calcular(const Matriz<double>& prediccion, const Matriz<double>& objetivo) const;
    Matriz<double> gradiente(const Matriz<double>& prediccion, const Matriz<double>& objetivo) const;

    TipoPerdida tipo() const noexcept { return tipo_; }

private:
    TipoPerdida tipo_;
};

#endif
