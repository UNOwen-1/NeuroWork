#include "neurowork/neurowork.hpp"

#include <iostream>
#include <memory>

int main() {
    try {
        neurowork::RedNeuronal red;
        red.agregarCapa(std::make_unique<neurowork::CapaDensa>(1, 16, 42));
        red.agregarCapa(std::make_unique<neurowork::CapaActivacion>(neurowork::TipoActivacion::ReLU));
        red.agregarCapa(std::make_unique<neurowork::CapaDensa>(16, 1, 43));

        std::cout << "[Ejemplo Cuadrática] Arquitectura base creada (" << red.cantidadCapas() << " capas).\n";
        // TODO(Semana 3): Generar muestras de función cuadrática, entrenar y validar MSE <= 0.01.
        return 0;
    } catch (const neurowork::NeuroWorkError& err) {
        std::cerr << "[Error NeuroWork] " << err.what() << "\n";
        return 1;
    }
}
