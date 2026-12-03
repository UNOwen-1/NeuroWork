#include "neurowork/neural_network/capa_activacion.h"
#include "neurowork/neural_network/capa_densa.h"
#include "neurowork/neural_network/red_neuronal.h"
#include "test_runner.h"

#include <iostream>
#include <memory>

using namespace std;

int main() {
    RedNeuronal red;
    red.agregarCapa(make_unique<CapaDensa>(2, 3, 42));
    red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
    red.agregarCapa(make_unique<CapaDensa>(3, 1, 43));
    red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

    NW_ASSERT_TRUE(red.cantidadCapas() == 4);
    NW_ASSERT_TRUE(red.capa(0).tipo() == "CapaDensa");
    NW_ASSERT_TRUE(red.capa(1).tipo() == "ReLU");
    NW_ASSERT_TRUE(red.capa(3).tipo() == "Sigmoide");

    Matriz<double> x(2, 2, 0.5);
    Matriz<double> y = red.propagar(x);
    NW_ASSERT_TRUE(y.filas() == 2 && y.columnas() == 1);
    NW_ASSERT_TRUE(y(0, 0) > 0.0 && y(0, 0) < 1.0);

    red.reiniciarGradientes();
    Matriz<double> gradOut(2, 1, 1.0);
    Matriz<double> gradIn = red.retropropagar(gradOut);
    NW_ASSERT_TRUE(gradIn.filas() == 2 && gradIn.columnas() == 2);

    const auto* densa0 = dynamic_cast<const CapaDensa*>(&red.capa(0));
    NW_ASSERT_TRUE(densa0 != nullptr);
    NW_ASSERT_TRUE(densa0->gradientePesos().filas() == 2 && densa0->gradientePesos().columnas() == 3);

    RedNeuronal clon = red.clonar();
    Matriz<double> yClon = clon.propagar(x);
    NW_ASSERT_NEAR(y(0, 0), yClon(0, 0), 1e-12);
    NW_ASSERT_NEAR(y(1, 0), yClon(1, 0), 1e-12);

    NW_ASSERT_THROWS(red.agregarCapa(nullptr), DatosInvalidos);
    NW_ASSERT_THROWS(red.capa(10), DimensionesInvalidas);

    cout << "[OK] test_red_neuronal\n";
    return 0;
}
