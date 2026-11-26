#include "neurowork/neurowork.hpp"

#include <iostream>
#include <memory>

int main() {
    try {
        neurowork::RedNeuronal red;
        red.agregarCapa(std::make_unique<neurowork::CapaDensa>(2, 4, 42));
        red.agregarCapa(std::make_unique<neurowork::CapaActivacion>(neurowork::TipoActivacion::ReLU));
        red.agregarCapa(std::make_unique<neurowork::CapaDensa>(4, 1, 43));
        red.agregarCapa(std::make_unique<neurowork::CapaActivacion>(neurowork::TipoActivacion::Sigmoide));

        neurowork::Matriz<double> entradas(4, 2, 0.0);
        entradas(1, 1) = 1.0;
        entradas(2, 0) = 1.0;
        entradas(3, 0) = 1.0;
        entradas(3, 1) = 1.0;

        const neurowork::Matriz<double> salidaInicial = red.propagar(entradas);
        std::cout << "[Ejemplo XOR] Propagación hacia adelante inicial:\n" << salidaInicial;
        return 0;
    } catch (const neurowork::NeuroWorkError& err) {
        std::cerr << "[Error NeuroWork] " << err.what() << "\n";
        return 1;
    }
}
