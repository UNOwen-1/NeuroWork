#include "neurowork/trainer/optimizador.h"

#include "neurowork/excepciones.h"
#include "neurowork/neural_network/capa_densa.h"

using namespace std;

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
        Matriz<double>& pesos = densa->pesos();
        const Matriz<double>& gradPesos = densa->gradientePesos();
        for (size_t i = 0; i < pesos.filas(); ++i) {
            for (size_t j = 0; j < pesos.columnas(); ++j) {
                pesos(i, j) -= tasaAprendizaje_ * gradPesos(i, j);
            }
        }
        Matriz<double>& sesgos = densa->sesgos();
        const Matriz<double>& gradSesgos = densa->gradienteSesgos();
        for (size_t j = 0; j < sesgos.columnas(); ++j) {
            sesgos(0, j) -= tasaAprendizaje_ * gradSesgos(0, j);
        }
    }
}
