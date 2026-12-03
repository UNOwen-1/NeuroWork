#ifndef NEUROWORK_NEURAL_NETWORK_RED_NEURONAL_H
#define NEUROWORK_NEURAL_NETWORK_RED_NEURONAL_H

#include "neurowork/neural_network/capa.h"

#include <cstddef>
#include <memory>
#include <vector>

using namespace std;

class RedNeuronal {
public:
    RedNeuronal() = default;

    void agregarCapa(unique_ptr<Capa> capa);

    Matriz<double> propagar(const Matriz<double>& entrada);
    Matriz<double> retropropagar(const Matriz<double>& gradSalida);
    void reiniciarGradientes();
    RedNeuronal clonar() const;

    size_t cantidadCapas() const noexcept { return capas_.size(); }
    const Capa& capa(size_t indice) const;
    Capa& capa(size_t indice);

    const vector<unique_ptr<Capa>>& capas() const noexcept { return capas_; }
    vector<unique_ptr<Capa>>& capas() noexcept { return capas_; }

private:
    vector<unique_ptr<Capa>> capas_;
};

#endif
