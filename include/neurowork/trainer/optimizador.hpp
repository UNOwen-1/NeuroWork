#ifndef NEUROWORK_TRAINER_OPTIMIZADOR_HPP
#define NEUROWORK_TRAINER_OPTIMIZADOR_HPP

#include "neurowork/neural_network/red_neuronal.hpp"

namespace neurowork {

/**
 * @brief Optimizador por descenso de gradiente con tasa de aprendizaje fija.
 */
class Optimizador {
public:
    explicit Optimizador(double tasaAprendizaje = 0.01);

    void actualizar(RedNeuronal& red) const;

    double tasaAprendizaje() const noexcept { return tasaAprendizaje_; }
    void establecerTasaAprendizaje(double tasaAprendizaje);

private:
    double tasaAprendizaje_;
};

}  // namespace neurowork

#endif  // NEUROWORK_TRAINER_OPTIMIZADOR_HPP
