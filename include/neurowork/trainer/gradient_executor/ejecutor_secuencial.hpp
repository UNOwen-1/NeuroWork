#ifndef NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_SECUENCIAL_HPP
#define NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_SECUENCIAL_HPP

#include "neurowork/trainer/gradient_executor/ejecutor_gradientes.hpp"

namespace neurowork {

/**
 * @brief Ejecutor secuencial para el cálculo de gradientes sobre un mini-lote.
 */
class EjecutorSecuencial : public EjecutorGradientes {
public:
    double calcularGradientes(RedNeuronal& red,
                              const Perdida& perdida,
                              const Matriz<double>& entradasLote,
                              const Matriz<double>& objetivosLote) override;

    std::string nombre() const override { return "Secuencial"; }
    std::size_t numeroHilos() const noexcept override { return 1; }
};

}  // namespace neurowork

#endif  // NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_SECUENCIAL_HPP
