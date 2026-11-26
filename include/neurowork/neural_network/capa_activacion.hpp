#ifndef NEUROWORK_NEURAL_NETWORK_CAPA_ACTIVACION_HPP
#define NEUROWORK_NEURAL_NETWORK_CAPA_ACTIVACION_HPP

#include "neurowork/neural_network/capa.hpp"

namespace neurowork {

enum class TipoActivacion {
    ReLU,
    Sigmoide
};

/**
 * @brief Capa de función de activación no lineal (ReLU o Sigmoide).
 */
class CapaActivacion : public Capa {
public:
    explicit CapaActivacion(TipoActivacion activacion);

    Matriz<double> propagar(const Matriz<double>& entrada) override;
    Matriz<double> retropropagar(const Matriz<double>& gradSalida) override;
    std::string tipo() const override;

    TipoActivacion tipoActivacion() const noexcept { return activacion_; }

private:
    TipoActivacion activacion_;
    Matriz<double> ultimaEntrada_;
    Matriz<double> ultimaSalida_;
};

}  // namespace neurowork

#endif  // NEUROWORK_NEURAL_NETWORK_CAPA_ACTIVACION_HPP
