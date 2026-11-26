#ifndef NEUROWORK_TRAINER_PERDIDA_HPP
#define NEUROWORK_TRAINER_PERDIDA_HPP

#include "neurowork/matrix/matriz.hpp"

namespace neurowork {

enum class TipoPerdida {
    MSE,
    EntropiaCruzadaBinaria
};

/**
 * @brief Calcula la función de pérdida y su gradiente respecto a la salida.
 */
class Perdida {
public:
    explicit Perdida(TipoPerdida tipo = TipoPerdida::MSE);

    double calcular(const Matriz<double>& prediccion, const Matriz<double>& objetivo) const;
    Matriz<double> gradiente(const Matriz<double>& prediccion, const Matriz<double>& objetivo) const;

    TipoPerdida tipo() const noexcept { return tipo_; }

private:
    TipoPerdida tipo_;
};

}  // namespace neurowork

#endif  // NEUROWORK_TRAINER_PERDIDA_HPP
