#include "neurowork/trainer/perdida.hpp"

#include "neurowork/excepciones.hpp"

namespace neurowork {

Perdida::Perdida(TipoPerdida tipo) : tipo_(tipo) {}

double Perdida::calcular(const Matriz<double>& prediccion, const Matriz<double>& objetivo) const {
    if (prediccion.vacia() ||
        prediccion.filas() != objetivo.filas() ||
        prediccion.columnas() != objetivo.columnas()) {
        throw DimensionesInvalidas("Predicción y objetivo deben tener las mismas dimensiones no vacías.");
    }

    // TODO(Semana 2): Implementar cálculo completo de MSE y Entropía Cruzada Binaria.
    (void)tipo_;
    return 0.0;
}

Matriz<double> Perdida::gradiente(const Matriz<double>& prediccion, const Matriz<double>& objetivo) const {
    if (prediccion.vacia() ||
        prediccion.filas() != objetivo.filas() ||
        prediccion.columnas() != objetivo.columnas()) {
        throw DimensionesInvalidas("Predicción y objetivo deben tener las mismas dimensiones no vacías.");
    }

    // TODO(Semana 2): Implementar gradiente de MSE y Entropía Cruzada Binaria.
    return Matriz<double>(prediccion.filas(), prediccion.columnas(), 0.0);
}

}  // namespace neurowork
