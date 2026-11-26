#include "neurowork/neural_network/capa_densa.hpp"

#include "neurowork/excepciones.hpp"

#include <cmath>
#include <random>

namespace neurowork {

CapaDensa::CapaDensa(std::size_t entradas, std::size_t salidas, std::uint32_t semilla)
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

    std::mt19937 generador(semilla);
    const double limite = std::sqrt(2.0 / static_cast<double>(entradas_));
    std::normal_distribution<double> distribucion(0.0, limite);

    for (std::size_t i = 0; i < entradas_; ++i) {
        for (std::size_t j = 0; j < salidas_; ++j) {
            pesos_(i, j) = distribucion(generador);
        }
    }
}

Matriz<double> CapaDensa::propagar(const Matriz<double>& entrada) {
    if (entrada.vacia() || entrada.columnas() != entradas_) {
        throw DimensionesInvalidas("La entrada de CapaDensa no coincide con el número de entradas esperado.");
    }
    ultimaEntrada_ = entrada;
    Matriz<double> salida = entrada * pesos_;
    for (std::size_t i = 0; i < salida.filas(); ++i) {
        for (std::size_t j = 0; j < salida.columnas(); ++j) {
            salida(i, j) += sesgos_(0, j);
        }
    }
    return salida;
}

Matriz<double> CapaDensa::retropropagar(const Matriz<double>& gradSalida) {
    if (gradSalida.vacia() || gradSalida.columnas() != salidas_) {
        throw DimensionesInvalidas("El gradiente de salida en CapaDensa no coincide con el número de salidas.");
    }
    if (ultimaEntrada_.filas() != gradSalida.filas()) {
        throw DimensionesInvalidas("Debe ejecutarse propagar() antes de retropropagar() en CapaDensa.");
    }

    // TODO(Semana 2): Calcular gradPesos_, gradSesgos_ y gradiente respecto a la entrada.
    return Matriz<double>(ultimaEntrada_.filas(), entradas_, 0.0);
}

std::string CapaDensa::tipo() const {
    return "CapaDensa";
}

void CapaDensa::reiniciarGradientes() {
    gradPesos_ = Matriz<double>(entradas_, salidas_, 0.0);
    gradSesgos_ = Matriz<double>(1, salidas_, 0.0);
}

}  // namespace neurowork
