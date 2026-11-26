#ifndef NEUROWORK_NEURAL_NETWORK_CAPA_DENSA_HPP
#define NEUROWORK_NEURAL_NETWORK_CAPA_DENSA_HPP

#include "neurowork/neural_network/capa.hpp"

#include <cstddef>
#include <cstdint>

namespace neurowork {

/**
 * @brief Capa densa (totalmente conectada) con pesos y sesgos entrenables.
 */
class CapaDensa : public Capa {
public:
    CapaDensa(std::size_t entradas, std::size_t salidas, std::uint32_t semilla = 42);

    Matriz<double> propagar(const Matriz<double>& entrada) override;
    Matriz<double> retropropagar(const Matriz<double>& gradSalida) override;
    std::string tipo() const override;

    bool tieneParametros() const noexcept override { return true; }
    void reiniciarGradientes() override;

    std::size_t entradas() const noexcept { return entradas_; }
    std::size_t salidas() const noexcept { return salidas_; }

    const Matriz<double>& pesos() const noexcept { return pesos_; }
    const Matriz<double>& sesgos() const noexcept { return sesgos_; }
    Matriz<double>& pesos() noexcept { return pesos_; }
    Matriz<double>& sesgos() noexcept { return sesgos_; }

    const Matriz<double>& gradientePesos() const noexcept { return gradPesos_; }
    const Matriz<double>& gradienteSesgos() const noexcept { return gradSesgos_; }
    Matriz<double>& gradientePesos() noexcept { return gradPesos_; }
    Matriz<double>& gradienteSesgos() noexcept { return gradSesgos_; }

private:
    std::size_t entradas_;
    std::size_t salidas_;
    Matriz<double> pesos_;
    Matriz<double> sesgos_;
    Matriz<double> ultimaEntrada_;
    Matriz<double> gradPesos_;
    Matriz<double> gradSesgos_;
};

}  // namespace neurowork

#endif  // NEUROWORK_NEURAL_NETWORK_CAPA_DENSA_HPP
