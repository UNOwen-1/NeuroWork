#include "neurowork/trainer/optimizador.hpp"

#include "neurowork/excepciones.hpp"
#include "neurowork/neural_network/capa_densa.hpp"

namespace neurowork {

Optimizador::Optimizador(double tasaAprendizaje) : tasaAprendizaje_(tasaAprendizaje) {
    if (tasaAprendizaje_ <= 0.0) {
        throw DatosInvalidos("La tasa de aprendizaje debe ser mayor que cero.");
    }
}

void Optimizador::establecerTasaAprendizaje(double tasaAprendizaje) {
    if (tasaAprendizaje <= 0.0) {
        throw DatosInvalidos("La tasa de aprendizaje debe ser mayor que cero.");
    }
    tasaAprendizaje_ = tasaAprendizaje;
}

void Optimizador::actualizar(RedNeuronal& red) const {
    for (auto& capaPtr : red.capas()) {
        if (!capaPtr->tieneParametros()) {
            continue;
        }
        auto* densa = dynamic_cast<CapaDensa*>(capaPtr.get());
        if (!densa) {
            continue;
        }
        // TODO(Semana 2): Aplicar descenso de gradiente sobre pesos() y sesgos().
        (void)densa;
    }
}

}  // namespace neurowork
