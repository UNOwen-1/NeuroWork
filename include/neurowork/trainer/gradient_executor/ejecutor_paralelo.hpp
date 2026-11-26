#ifndef NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_PARALELO_HPP
#define NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_PARALELO_HPP

#include "neurowork/trainer/gradient_executor/ejecutor_gradientes.hpp"

#include <cstddef>

namespace neurowork {

/**
 * @brief Ejecutor paralelo que divide el mini-lote entre múltiples hilos.
 */
class EjecutorParalelo : public EjecutorGradientes {
public:
    explicit EjecutorParalelo(std::size_t numHilos = 2);

    double calcularGradientes(RedNeuronal& red,
                              const Perdida& perdida,
                              const Matriz<double>& entradasLote,
                              const Matriz<double>& objetivosLote) override;

    std::string nombre() const override { return "Paralelo"; }
    std::size_t numeroHilos() const noexcept override { return numHilos_; }

private:
    std::size_t numHilos_;
};

}  // namespace neurowork

#endif  // NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_PARALELO_HPP
