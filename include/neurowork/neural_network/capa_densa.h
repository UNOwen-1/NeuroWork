#ifndef NEUROWORK_NEURAL_NETWORK_CAPA_DENSA_H
#define NEUROWORK_NEURAL_NETWORK_CAPA_DENSA_H

#include "neurowork/neural_network/capa.h"

#include <cstddef>
#include <cstdint>

using namespace std;

class CapaDensa : public Capa {
public:
    CapaDensa(size_t entradas, size_t salidas, uint32_t semilla = 42);

    Matriz<double> propagar(const Matriz<double>& entrada) override;
    Matriz<double> retropropagar(const Matriz<double>& gradSalida) override;
    string tipo() const override;
    unique_ptr<Capa> clonar() const override;

    bool tieneParametros() const noexcept override { return true; }
    void reiniciarGradientes() override;

    size_t entradas() const noexcept { return entradas_; }
    size_t salidas() const noexcept { return salidas_; }

    const Matriz<double>& pesos() const noexcept { return pesos_; }
    const Matriz<double>& sesgos() const noexcept { return sesgos_; }
    Matriz<double>& pesos() noexcept { return pesos_; }
    Matriz<double>& sesgos() noexcept { return sesgos_; }

    const Matriz<double>& gradientePesos() const noexcept { return gradPesos_; }
    const Matriz<double>& gradienteSesgos() const noexcept { return gradSesgos_; }
    Matriz<double>& gradientePesos() noexcept { return gradPesos_; }
    Matriz<double>& gradienteSesgos() noexcept { return gradSesgos_; }

private:
    size_t entradas_;
    size_t salidas_;
    Matriz<double> pesos_;
    Matriz<double> sesgos_;
    Matriz<double> ultimaEntrada_;
    Matriz<double> gradPesos_;
    Matriz<double> gradSesgos_;
};

#endif
