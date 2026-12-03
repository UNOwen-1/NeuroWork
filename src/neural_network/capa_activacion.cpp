#include "neurowork/neural_network/capa_activacion.h"

#include "neurowork/excepciones.h"

#include <algorithm>
#include <cmath>

using namespace std;

CapaActivacion::CapaActivacion(TipoActivacion activacion)
    : activacion_(activacion), ultimaEntrada_(), ultimaSalida_() {}

Matriz<double> CapaActivacion::propagar(const Matriz<double>& entrada) {
    if (entrada.vacia()) {
        throw DimensionesInvalidas("La entrada de CapaActivacion no puede estar vacia.");
    }
    ultimaEntrada_ = entrada;
    Matriz<double> salida(entrada.filas(), entrada.columnas(), 0.0);

    for (size_t i = 0; i < entrada.filas(); ++i) {
        for (size_t j = 0; j < entrada.columnas(); ++j) {
            const double x = entrada(i, j);
            if (activacion_ == TipoActivacion::ReLU) {
                salida(i, j) = max(0.0, x);
            } else {
                if (x >= 0.0) {
                    salida(i, j) = 1.0 / (1.0 + exp(-x));
                } else {
                    const double ex = exp(x);
                    salida(i, j) = ex / (1.0 + ex);
                }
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

    Matriz<double> gradEntrada(gradSalida.filas(), gradSalida.columnas(), 0.0);
    for (size_t i = 0; i < gradSalida.filas(); ++i) {
        for (size_t j = 0; j < gradSalida.columnas(); ++j) {
            const double g = gradSalida(i, j);
            if (activacion_ == TipoActivacion::ReLU) {
                gradEntrada(i, j) = ultimaEntrada_(i, j) > 0.0 ? g : 0.0;
            } else {
                const double s = ultimaSalida_(i, j);
                gradEntrada(i, j) = g * s * (1.0 - s);
            }
        }
    }
    return gradEntrada;
}

string CapaActivacion::tipo() const {
    return activacion_ == TipoActivacion::ReLU ? "ReLU" : "Sigmoide";
}

unique_ptr<Capa> CapaActivacion::clonar() const {
    return make_unique<CapaActivacion>(activacion_);
}
