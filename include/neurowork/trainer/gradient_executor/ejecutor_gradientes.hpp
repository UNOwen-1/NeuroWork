#ifndef NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_GRADIENTES_HPP
#define NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_GRADIENTES_HPP

#include "neurowork/matrix/matriz.hpp"
#include "neurowork/neural_network/red_neuronal.hpp"
#include "neurowork/trainer/perdida.hpp"

#include <cstddef>
#include <string>

namespace neurowork {

/**
 * @brief Interfaz abstracta para calcular gradientes de un mini-lote (secuencial o paralelo).
 */
class EjecutorGradientes {
public:
    virtual ~EjecutorGradientes() = default;

    virtual double calcularGradientes(RedNeuronal& red,
                                      const Perdida& perdida,
                                      const Matriz<double>& entradasLote,
                                      const Matriz<double>& objetivosLote) = 0;

    virtual std::string nombre() const = 0;
    virtual std::size_t numeroHilos() const noexcept = 0;
};

}  // namespace neurowork

#endif  // NEUROWORK_TRAINER_GRADIENT_EXECUTOR_EJECUTOR_GRADIENTES_HPP
