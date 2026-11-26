#include "neurowork/neurowork.hpp"

#include <exception>
#include <iostream>
#include <string>

namespace {

void imprimirUso() {
    std::cout << "NeuroWork - Framework ligero de redes neuronales en C++\n"
              << "Uso:\n"
              << "  neurowork_app [--experimento xor|iris|cuadratica|benchmark]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        std::string experimento = "xor";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                imprimirUso();
                return 0;
            }
            if (arg == "--experimento" && i + 1 < argc) {
                experimento = argv[++i];
            } else {
                throw neurowork::DatosInvalidos("Argumento no reconocido: " + arg);
            }
        }

        std::cout << "[NeuroWork] Esqueleto inicializado. Experimento seleccionado: "
                  << experimento << "\n";

        if (experimento != "xor" && experimento != "iris" &&
            experimento != "cuadratica" && experimento != "benchmark") {
            throw neurowork::DatosInvalidos("Experimento desconocido: " + experimento);
        }

        // TODO(Semana 2-3): Conectar ejecución de experimentos XOR, Iris, Cuadrática y Benchmark.
        return 0;
    } catch (const neurowork::NeuroWorkError& err) {
        std::cerr << "[Error NeuroWork] " << err.what() << "\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << "[Error inesperado] " << err.what() << "\n";
        return 1;
    }
}
