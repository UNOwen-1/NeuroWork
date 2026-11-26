#include "neurowork/trainer/gradient_executor/ejecutor_paralelo.hpp"

#include "neurowork/excepciones.hpp"

namespace neurowork {

EjecutorParalelo::EjecutorParalelo(std::size_t numHilos) : numHilos_(numHilos) {
    if (numHilos_ == 0) {
        throw DatosInvalidos("El número de hilos para EjecutorParalelo debe ser al menos 1.");
    }
}

double EjecutorParalelo::calcularGradientes(RedNeuronal& red,
                                            const Perdida& perdida,
                                            const Matriz<double>& entradasLote,
                                            const Matriz<double>& objetivosLote) {
    if (entradasLote.vacia() || entradasLote.filas() != objetivosLote.filas()) {
        throw DimensionesInvalidas("Las dimensiones del mini-lote no coinciden.");
    }

    // TODO(Semana 3): Dividir el mini-lote entre numHilos_ hilos con acumuladores locales
    // de gradientes y combinarlos al finalizar para evitar condiciones de carrera.
    red.reiniciarGradientes();
    const Matriz<double> predicciones = red.propagar(entradasLote);
    const double valorPerdida = perdida.calcular(predicciones, objetivosLote);
    const Matriz<double> gradSalida = perdida.gradiente(predicciones, objetivosLote);
    red.retropropagar(gradSalida);

    return valorPerdida;
}

}  // namespace neurowork
