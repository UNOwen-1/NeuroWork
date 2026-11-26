#include "neurowork/neural_network/red_neuronal.hpp"

#include "neurowork/excepciones.hpp"

namespace neurowork {

void RedNeuronal::agregarCapa(std::unique_ptr<Capa> capa) {
    if (!capa) {
        throw DatosInvalidos("No se puede agregar una capa nula a RedNeuronal.");
    }
    capas_.push_back(std::move(capa));
}

Matriz<double> RedNeuronal::propagar(const Matriz<double>& entrada) {
    if (capas_.empty()) {
        throw DatosInvalidos("La red neuronal no tiene capas configuradas.");
    }
    Matriz<double> actual = entrada;
    for (auto& capa : capas_) {
        actual = capa->propagar(actual);
    }
    return actual;
}

Matriz<double> RedNeuronal::retropropagar(const Matriz<double>& gradSalida) {
    if (capas_.empty()) {
        throw DatosInvalidos("La red neuronal no tiene capas configuradas.");
    }
    Matriz<double> grad = gradSalida;
    for (auto it = capas_.rbegin(); it != capas_.rend(); ++it) {
        grad = (*it)->retropropagar(grad);
    }
    return grad;
}

void RedNeuronal::reiniciarGradientes() {
    for (auto& capa : capas_) {
        capa->reiniciarGradientes();
    }
}

const Capa& RedNeuronal::capa(std::size_t indice) const {
    if (indice >= capas_.size()) {
        throw DimensionesInvalidas("Índice de capa fuera de rango.");
    }
    return *capas_[indice];
}

Capa& RedNeuronal::capa(std::size_t indice) {
    if (indice >= capas_.size()) {
        throw DimensionesInvalidas("Índice de capa fuera de rango.");
    }
    return *capas_[indice];
}

}  // namespace neurowork
