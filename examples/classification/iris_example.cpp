#include "neurowork/neurowork.hpp"

#include <iostream>
#include <memory>

int main() {
    try {
        neurowork::RedNeuronal red;
        red.agregarCapa(std::make_unique<neurowork::CapaDensa>(4, 8, 42));
        red.agregarCapa(std::make_unique<neurowork::CapaActivacion>(neurowork::TipoActivacion::ReLU));
        red.agregarCapa(std::make_unique<neurowork::CapaDensa>(8, 3, 43));
        red.agregarCapa(std::make_unique<neurowork::CapaActivacion>(neurowork::TipoActivacion::Sigmoide));

        std::cout << "[Ejemplo Iris] Arquitectura base creada (" << red.cantidadCapas() << " capas).\n";
        // TODO(Semana 2): Cargar partición train/test desde data/iris/, entrenar y evaluar exactitud >= 85 %.
        return 0;
    } catch (const neurowork::NeuroWorkError& err) {
        std::cerr << "[Error NeuroWork] " << err.what() << "\n";
        return 1;
    }
}
