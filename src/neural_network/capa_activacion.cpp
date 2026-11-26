#include "neurowork/neural_network/capa_activacion.hpp"

#include "neurowork/excepciones.hpp"

#include <algorithm>
#include <cmath>

namespace neurowork {

CapaActivacion::CapaActivacion(TipoActivacion activacion)
    : activacion_(activacion), ultimaEntrada_(), ultimaSalida_() {}

Matriz<double> CapaActivacion::propagar(const Matriz<double>& entrada) {
    if (entrada.vacia()) {
        throw DimensionesInvalidas("La entrada de CapaActivacion no puede estar vacía.");
    }
    ultimaEntrada_ = entrada;
    Matriz<double> salida(entrada.filas(), entrada.columnas(), 0.0);

    for (std::size_t i = 0; i < entrada.filas(); ++i) {
        for (std::size_t j = 0; j < entrada.columnas(); ++j) {
            const double x = entrada(i, j);
            if (activacion_ == TipoActivacion::ReLU) {
                salida(i, j) = std::max(0.0, x);
            } else {
                salida(i, j) = 1.0 / (1.0 + std::exp(-x));
            }
        }
    }

    ultimaSalida_ = salida;
    return salida;
}

Matriz<double> CapaActivacion::retropropagar(const Matriz<double>& gradSalida) {
    if (gradSalida.filas() != ultimaEntrada_.filas() ||
        gradSalida.columnas() != ultimaEntrada_.columnas()) {
        throw DimensionesInvalidas("Las dimensiones del gradiente en CapaActivacion no coinciden.");
    }

    // TODO(Semana 2): Implementar derivada de ReLU y Sigmoide elemento a elemento.
    return Matriz<double>(gradSalida.filas(), gradSalida.columnas(), 0.0);
}

std::string CapaActivacion::tipo() const {
    return activacion_ == TipoActivacion::ReLU ? "ReLU" : "Sigmoide";
}

}  // namespace neurowork
