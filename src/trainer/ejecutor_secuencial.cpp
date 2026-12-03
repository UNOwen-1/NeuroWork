#include "neurowork/trainer/gradient_executor/ejecutor_secuencial.h"

#include "neurowork/excepciones.h"

using namespace std;

double EjecutorSecuencial::calcularGradientes(RedNeuronal& red,
                                              const Perdida& perdida,
                                              const Matriz<double>& entradasLote,
                                              const Matriz<double>& objetivosLote) {
    if (entradasLote.vacia() || entradasLote.filas() != objetivosLote.filas()) {
        throw DimensionesInvalidas("Las dimensiones del mini-lote no coinciden.");
    }

    red.reiniciarGradientes();
    const Matriz<double> predicciones = red.propagar(entradasLote);
    const double valorPerdida = perdida.calcular(predicciones, objetivosLote);
    const Matriz<double> gradSalida = perdida.gradiente(predicciones, objetivosLote);
    red.retropropagar(gradSalida);

    return valorPerdida;
}
