#include "neurowork/neural_network/capa_densa.h"

#include "neurowork/excepciones.h"

#include <cmath>
#include <random>

using namespace std;

CapaDensa::CapaDensa(size_t entradas, size_t salidas, uint32_t semilla)
    : entradas_(entradas),
      salidas_(salidas),
      pesos_(entradas, salidas, 0.0),
      sesgos_(1, salidas, 0.0),
      ultimaEntrada_(),
      gradPesos_(entradas, salidas, 0.0),
      gradSesgos_(1, salidas, 0.0) {
    if (entradas_ == 0 || salidas_ == 0) {
        throw DimensionesInvalidas("CapaDensa requiere entradas y salidas mayores que cero.");
    }

    mt19937 generador(semilla);
    const double desviacion = sqrt(2.0 / static_cast<double>(entradas_));
    normal_distribution<double> distribucion(0.0, desviacion);

    for (size_t i = 0; i < entradas_; ++i) {
        for (size_t j = 0; j < salidas_; ++j) {
            pesos_(i, j) = distribucion(generador);
        }
    }
}

Matriz<double> CapaDensa::propagar(const Matriz<double>& entrada) {
    if (entrada.vacia() || entrada.columnas() != entradas_) {
        throw DimensionesInvalidas("La entrada de CapaDensa no coincide con el numero de entradas esperado.");
    }
    ultimaEntrada_ = entrada;
    Matriz<double> salida = entrada * pesos_;
    for (size_t i = 0; i < salida.filas(); ++i) {
        for (size_t j = 0; j < salida.columnas(); ++j) {
            salida(i, j) += sesgos_(0, j);
        }
    }
    return salida;
}

Matriz<double> CapaDensa::retropropagar(const Matriz<double>& gradSalida) {
    if (gradSalida.vacia() || gradSalida.columnas() != salidas_) {
        throw DimensionesInvalidas("El gradiente de salida en CapaDensa no coincide con el numero de salidas.");
    }
    if (ultimaEntrada_.filas() != gradSalida.filas()) {
        throw DimensionesInvalidas("Debe ejecutarse propagar() antes de retropropagar() en CapaDensa.");
    }

    gradPesos_ += ultimaEntrada_.transponer() * gradSalida;
    for (size_t i = 0; i < gradSalida.filas(); ++i) {
        for (size_t j = 0; j < salidas_; ++j) {
            gradSesgos_(0, j) += gradSalida(i, j);
        }
    }

    return gradSalida * pesos_.transponer();
}

string CapaDensa::tipo() const {
    return "CapaDensa";
}

unique_ptr<Capa> CapaDensa::clonar() const {
    auto copia = make_unique<CapaDensa>(entradas_, salidas_, 0);
    copia->pesos_ = pesos_;
    copia->sesgos_ = sesgos_;
    return copia;
}

void CapaDensa::reiniciarGradientes() {
    gradPesos_ = Matriz<double>(entradas_, salidas_, 0.0);
    gradSesgos_ = Matriz<double>(1, salidas_, 0.0);
}
