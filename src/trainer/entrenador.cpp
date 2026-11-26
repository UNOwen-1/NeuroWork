#include "neurowork/trainer/entrenador.hpp"

#include "neurowork/excepciones.hpp"

#include <chrono>

namespace neurowork {

Entrenador::Entrenador(Perdida perdida,
                       Optimizador optimizador,
                       std::unique_ptr<EjecutorGradientes> ejecutor)
    : perdida_(perdida), optimizador_(optimizador), ejecutor_(std::move(ejecutor)) {
    if (!ejecutor_) {
        throw DatosInvalidos("Entrenador requiere un EjecutorGradientes válido.");
    }
}

ResultadoEntrenamiento Entrenador::entrenar(RedNeuronal& red,
                                            const Matriz<double>& entradas,
                                            const Matriz<double>& objetivos,
                                            const ConfiguracionEntrenamiento& configuracion) {
    if (entradas.vacia() || entradas.filas() != objetivos.filas()) {
        throw DimensionesInvalidas("Las entradas y objetivos de entrenamiento deben tener la misma cantidad de muestras.");
    }
    if (configuracion.epocas == 0 || configuracion.tamanoLote == 0) {
        throw DatosInvalidos("Las épocas y el tamaño de lote deben ser mayores que cero.");
    }

    ResultadoEntrenamiento resultado;
    resultado.historialPerdida.reserve(configuracion.epocas);

    const auto inicio = std::chrono::steady_clock::now();

    // TODO(Semana 2): Implementar división en mini-lotes, barajado por época con semilla
    // y actualización iterativa de parámetros.
    for (std::size_t epoca = 0; epoca < configuracion.epocas; ++epoca) {
        const double perdidaEpoca = ejecutor_->calcularGradientes(red, perdida_, entradas, objetivos);
        optimizador_.actualizar(red);
        resultado.historialPerdida.push_back(perdidaEpoca);
    }

    const auto fin = std::chrono::steady_clock::now();
    resultado.tiempoTotalMs =
        std::chrono::duration<double, std::milli>(fin - inicio).count();

    return resultado;
}

}  // namespace neurowork
