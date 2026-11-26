#ifndef NEUROWORK_NEURAL_NETWORK_CAPA_HPP
#define NEUROWORK_NEURAL_NETWORK_CAPA_HPP

#include "neurowork/matrix/matriz.hpp"

#include <cstddef>
#include <string>

namespace neurowork {

/**
 * @brief Clase base abstracta para todas las capas de la red neuronal.
 */
class Capa {
public:
    virtual ~Capa() = default;

    virtual Matriz<double> propagar(const Matriz<double>& entrada) = 0;
    virtual Matriz<double> retropropagar(const Matriz<double>& gradSalida) = 0;
    virtual std::string tipo() const = 0;

    virtual bool tieneParametros() const noexcept { return false; }
    virtual void reiniciarGradientes() {}
};

}  // namespace neurowork

#endif  // NEUROWORK_NEURAL_NETWORK_CAPA_HPP
