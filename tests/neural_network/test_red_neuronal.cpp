#include "neurowork/neural_network/capa_activacion.hpp"
#include "neurowork/neural_network/capa_densa.hpp"
#include "neurowork/neural_network/red_neuronal.hpp"
#include "test_runner.hpp"

#include <iostream>
#include <memory>

int main() {
    using namespace neurowork;

    RedNeuronal red;
    red.agregarCapa(std::make_unique<CapaDensa>(2, 3, 42));
    red.agregarCapa(std::make_unique<CapaActivacion>(TipoActivacion::ReLU));
    red.agregarCapa(std::make_unique<CapaDensa>(3, 1, 43));
    red.agregarCapa(std::make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

    NW_ASSERT_TRUE(red.cantidadCapas() == 4);
    NW_ASSERT_TRUE(red.capa(0).tipo() == "CapaDensa");
    NW_ASSERT_TRUE(red.capa(1).tipo() == "ReLU");
    NW_ASSERT_TRUE(red.capa(3).tipo() == "Sigmoide");

    Matriz<double> x(2, 2, 0.5);
    Matriz<double> y = red.propagar(x);
    NW_ASSERT_TRUE(y.filas() == 2 && y.columnas() == 1);
    NW_ASSERT_TRUE(y(0, 0) > 0.0 && y(0, 0) < 1.0);

    NW_ASSERT_THROWS(red.agregarCapa(nullptr), DatosInvalidos);
    NW_ASSERT_THROWS(red.capa(10), DimensionesInvalidas);

    std::cout << "[OK] test_red_neuronal\n";
    return 0;
}
