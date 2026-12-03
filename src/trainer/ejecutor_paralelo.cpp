#include "neurowork/trainer/gradient_executor/ejecutor_paralelo.h"

#include "neurowork/excepciones.h"
#include "neurowork/neural_network/capa_densa.h"

#include <algorithm>
#include <thread>
#include <vector>

using namespace std;

EjecutorParalelo::EjecutorParalelo(size_t numHilos) : numHilos_(numHilos) {
    if (numHilos_ == 0) {
        throw DatosInvalidos("El numero de hilos para EjecutorParalelo debe ser al menos 1.");
    }
}

double EjecutorParalelo::calcularGradientes(RedNeuronal& red,
                                            const Perdida& perdida,
                                            const Matriz<double>& entradasLote,
                                            const Matriz<double>& objetivosLote) {
    if (entradasLote.vacia() || entradasLote.filas() != objetivosLote.filas()) {
        throw DimensionesInvalidas("Las dimensiones del mini-lote no coinciden.");
    }

    const size_t totalMuestras = entradasLote.filas();
    const size_t hilosUsados = min(numHilos_, totalMuestras);

    if (hilosUsados <= 1) {
        red.reiniciarGradientes();
        const Matriz<double> predicciones = red.propagar(entradasLote);
        const double valorPerdida = perdida.calcular(predicciones, objetivosLote);
        const Matriz<double> gradSalida = perdida.gradiente(predicciones, objetivosLote);
        red.retropropagar(gradSalida);
        return valorPerdida;
    }

    vector<RedNeuronal> redesLocales;
    redesLocales.reserve(hilosUsados);
    for (size_t t = 0; t < hilosUsados; ++t) {
        redesLocales.push_back(red.clonar());
    }

    vector<double> perdidasPonderadas(hilosUsados, 0.0);
    vector<size_t> inicios(hilosUsados, 0);
    vector<size_t> fines(hilosUsados, 0);

    const size_t base = totalMuestras / hilosUsados;
    const size_t resto = totalMuestras % hilosUsados;
    size_t cursor = 0;
    for (size_t t = 0; t < hilosUsados; ++t) {
        const size_t tam = base + (t < resto ? 1 : 0);
        inicios[t] = cursor;
        fines[t] = cursor + tam;
        cursor += tam;
    }

    vector<thread> hilos;
    hilos.reserve(hilosUsados);
    for (size_t t = 0; t < hilosUsados; ++t) {
        hilos.emplace_back([&, t]() {
            const size_t inicio = inicios[t];
            const size_t fin = fines[t];
            const size_t nLocal = fin - inicio;

            Matriz<double> subEntradas(nLocal, entradasLote.columnas(), 0.0);
            Matriz<double> subObjetivos(nLocal, objetivosLote.columnas(), 0.0);
            for (size_t i = 0; i < nLocal; ++i) {
                for (size_t j = 0; j < entradasLote.columnas(); ++j) {
                    subEntradas(i, j) = entradasLote(inicio + i, j);
                }
                for (size_t j = 0; j < objetivosLote.columnas(); ++j) {
                    subObjetivos(i, j) = objetivosLote(inicio + i, j);
                }
            }

            RedNeuronal& redLocal = redesLocales[t];
            redLocal.reiniciarGradientes();
            const Matriz<double> pred = redLocal.propagar(subEntradas);
            const double lossLocal = perdida.calcular(pred, subObjetivos);
            const Matriz<double> gradOut = perdida.gradiente(pred, subObjetivos);
            redLocal.retropropagar(gradOut);
            perdidasPonderadas[t] = lossLocal * static_cast<double>(nLocal);
        });
    }

    for (auto& h : hilos) {
        h.join();
    }

    red.reiniciarGradientes();
    double sumaPerdidas = 0.0;
    for (size_t t = 0; t < hilosUsados; ++t) {
        sumaPerdidas += perdidasPonderadas[t];
        const double factor = static_cast<double>(fines[t] - inicios[t]) / static_cast<double>(totalMuestras);
        const RedNeuronal& redLocal = redesLocales[t];
        for (size_t c = 0; c < red.cantidadCapas(); ++c) {
            if (!red.capa(c).tieneParametros()) {
                continue;
            }
            auto* dst = dynamic_cast<CapaDensa*>(&red.capa(c));
            const auto* src = dynamic_cast<const CapaDensa*>(&redLocal.capa(c));
            if (!dst || !src) {
                continue;
            }
            Matriz<double>& dstGP = dst->gradientePesos();
            const Matriz<double>& srcGP = src->gradientePesos();
            for (size_t i = 0; i < dstGP.filas(); ++i) {
                for (size_t j = 0; j < dstGP.columnas(); ++j) {
                    dstGP(i, j) += factor * srcGP(i, j);
                }
            }
            Matriz<double>& dstGS = dst->gradienteSesgos();
            const Matriz<double>& srcGS = src->gradienteSesgos();
            for (size_t j = 0; j < dstGS.columnas(); ++j) {
                dstGS(0, j) += factor * srcGS(0, j);
            }
        }
    }

    return sumaPerdidas / static_cast<double>(totalMuestras);
}
