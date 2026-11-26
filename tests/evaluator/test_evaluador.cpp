#include "neurowork/evaluator/evaluador.hpp"
#include "neurowork/neural_network/capa_densa.hpp"
#include "neurowork/serialization/serializador_binario.hpp"
#include "test_runner.hpp"

#include <iostream>
#include <memory>

int main() {
    using namespace neurowork;

    Matriz<double> pred(2, 1, 0.8);
    pred(1, 0) = 0.2;
    Matriz<double> obj(2, 1, 1.0);
    obj(1, 0) = 0.0;

    const ResultadoClasificacion cls = MetricasClasificacion::evaluarBinaria(pred, obj, 0.5);
    NW_ASSERT_TRUE(cls.total == 2);
    NW_ASSERT_TRUE(cls.aciertos == 2);
    NW_ASSERT_NEAR(cls.exactitud, 1.0, 1e-12);

    const ResultadoRegresion reg = MetricasRegresion::evaluar(pred, obj);
    NW_ASSERT_NEAR(reg.mse, 0.04, 1e-12);

    NW_ASSERT_THROWS(SerializadorBinario::cargar("archivo_inexistente.nwk"), ArchivoModeloInvalido);

    RedNeuronal vacia;
    NW_ASSERT_THROWS(SerializadorBinario::guardar(vacia, "vacia.nwk"), DatosInvalidos);

    std::cout << "[OK] test_evaluador\n";
    return 0;
}
