#include "neurowork/neural_network/red_neuronal.h"

#include "neurowork/excepciones.h"

using namespace std;

void RedNeuronal::agregarCapa(unique_ptr<Capa> capa) {
    if (!capa) {
        throw DatosInvalidos("No se puede agregar una capa nula a RedNeuronal.");
    }
    capas_.push_back(move(capa));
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

RedNeuronal RedNeuronal::clonar() const {
    RedNeuronal copia;
    for (const auto& capa : capas_) {
        copia.agregarCapa(capa->clonar());
    }
    return copia;
}

const Capa& RedNeuronal::capa(size_t indice) const {
    if (indice >= capas_.size()) {
        throw DimensionesInvalidas("Indice de capa fuera de rango.");
    }
    return *capas_[indice];
}

Capa& RedNeuronal::capa(size_t indice) {
    if (indice >= capas_.size()) {
        throw DimensionesInvalidas("Indice de capa fuera de rango.");
    }
    return *capas_[indice];
}
