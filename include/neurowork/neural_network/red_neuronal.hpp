#ifndef NEUROWORK_NEURAL_NETWORK_RED_NEURONAL_HPP
#define NEUROWORK_NEURAL_NETWORK_RED_NEURONAL_HPP

#include "neurowork/neural_network/capa.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace neurowork {

/**
 * @brief Red neuronal feed-forward compuesta por capas conectadas secuencialmente.
 */
class RedNeuronal {
public:
    RedNeuronal() = default;

    void agregarCapa(std::unique_ptr<Capa> capa);

    Matriz<double> propagar(const Matriz<double>& entrada);
    Matriz<double> retropropagar(const Matriz<double>& gradSalida);
    void reiniciarGradientes();

    std::size_t cantidadCapas() const noexcept { return capas_.size(); }
    const Capa& capa(std::size_t indice) const;
    Capa& capa(std::size_t indice);

    const std::vector<std::unique_ptr<Capa>>& capas() const noexcept { return capas_; }
    std::vector<std::unique_ptr<Capa>>& capas() noexcept { return capas_; }

private:
    std::vector<std::unique_ptr<Capa>> capas_;
};

}  // namespace neurowork

#endif  // NEUROWORK_NEURAL_NETWORK_RED_NEURONAL_HPP
