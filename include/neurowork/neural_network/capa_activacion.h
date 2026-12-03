#ifndef NEUROWORK_NEURAL_NETWORK_CAPA_ACTIVACION_H
#define NEUROWORK_NEURAL_NETWORK_CAPA_ACTIVACION_H

#include "neurowork/neural_network/capa.h"

using namespace std;

enum class TipoActivacion {
    ReLU,
    Sigmoide
};

class CapaActivacion : public Capa {
public:
    explicit CapaActivacion(TipoActivacion activacion);

    Matriz<double> propagar(const Matriz<double>& entrada) override;
    Matriz<double> retropropagar(const Matriz<double>& gradSalida) override;
    string tipo() const override;
    unique_ptr<Capa> clonar() const override;

    TipoActivacion tipoActivacion() const noexcept { return activacion_; }

private:
    TipoActivacion activacion_;
    Matriz<double> ultimaEntrada_;
    Matriz<double> ultimaSalida_;
};

#endif
