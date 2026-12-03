#include "neurowork/trainer/perdida.h"

#include "neurowork/excepciones.h"

#include <algorithm>
#include <cmath>

using namespace std;

Perdida::Perdida(TipoPerdida tipo) : tipo_(tipo) {}

double Perdida::calcular(const Matriz<double>& prediccion, const Matriz<double>& objetivo) const {
    if (prediccion.vacia() ||
        prediccion.filas() != objetivo.filas() ||
        prediccion.columnas() != objetivo.columnas()) {
        throw DimensionesInvalidas("Prediccion y objetivo deben tener las mismas dimensiones no vacias.");
    }

    const size_t total = prediccion.tamano();
    double suma = 0.0;

    if (tipo_ == TipoPerdida::MSE) {
        for (size_t i = 0; i < prediccion.filas(); ++i) {
            for (size_t j = 0; j < prediccion.columnas(); ++j) {
                const double diff = prediccion(i, j) - objetivo(i, j);
                suma += diff * diff;
            }
        }
    } else {
        for (size_t i = 0; i < prediccion.filas(); ++i) {
            for (size_t j = 0; j < prediccion.columnas(); ++j) {
                const double p = min(max(prediccion(i, j), 1e-12), 1.0 - 1e-12);
                const double y = objetivo(i, j);
                suma += -(y * log(p) + (1.0 - y) * log(1.0 - p));
            }
        }
    }

    return suma / static_cast<double>(total);
}

Matriz<double> Perdida::gradiente(const Matriz<double>& prediccion, const Matriz<double>& objetivo) const {
    if (prediccion.vacia() ||
        prediccion.filas() != objetivo.filas() ||
        prediccion.columnas() != objetivo.columnas()) {
        throw DimensionesInvalidas("Prediccion y objetivo deben tener las mismas dimensiones no vacias.");
    }

    const double escala = 1.0 / static_cast<double>(prediccion.tamano());
    Matriz<double> grad(prediccion.filas(), prediccion.columnas(), 0.0);

    if (tipo_ == TipoPerdida::MSE) {
        for (size_t i = 0; i < prediccion.filas(); ++i) {
            for (size_t j = 0; j < prediccion.columnas(); ++j) {
                grad(i, j) = 2.0 * escala * (prediccion(i, j) - objetivo(i, j));
            }
        }
    } else {
        for (size_t i = 0; i < prediccion.filas(); ++i) {
            for (size_t j = 0; j < prediccion.columnas(); ++j) {
                const double p = min(max(prediccion(i, j), 1e-12), 1.0 - 1e-12);
                const double y = objetivo(i, j);
                grad(i, j) = escala * ((p - y) / (p * (1.0 - p)));
            }
        }
    }

    return grad;
}
