#include "neurowork/evaluator/evaluador.h"
#include "neurowork/neural_network/capa_activacion.h"
#include "neurowork/neural_network/capa_densa.h"
#include "neurowork/serialization/serializador_binario.h"
#include "test_runner.h"

#include <cstdio>
#include <iostream>
#include <memory>

using namespace std;

int main() {
    Matriz<double> pred(2, 1, 0.8);
    pred(1, 0) = 0.2;
    Matriz<double> obj(2, 1, 1.0);
    obj(1, 0) = 0.0;

    const ResultadoClasificacion cls = MetricasClasificacion::evaluarBinaria(pred, obj, 0.5);
    NW_ASSERT_TRUE(cls.total == 2);
    NW_ASSERT_TRUE(cls.aciertos == 2);
    NW_ASSERT_NEAR(cls.exactitud, 1.0, 1e-12);

    Matriz<double> predMulti(2, 3, 0.1);
    predMulti(0, 1) = 0.8;
    predMulti(1, 2) = 0.9;
    Matriz<double> objMulti(2, 3, 0.0);
    objMulti(0, 1) = 1.0;
    objMulti(1, 2) = 1.0;

    const ResultadoClasificacion clsMulti = MetricasClasificacion::evaluarMulticlase(predMulti, objMulti);
    NW_ASSERT_TRUE(clsMulti.aciertos == 2);
    NW_ASSERT_NEAR(clsMulti.exactitud, 1.0, 1e-12);

    const ResultadoRegresion reg = MetricasRegresion::evaluar(pred, obj);
    NW_ASSERT_NEAR(reg.mse, 0.04, 1e-12);

    RedNeuronal red;
    red.agregarCapa(make_unique<CapaDensa>(2, 4, 42));
    red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
    red.agregarCapa(make_unique<CapaDensa>(4, 1, 43));
    red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

    Matriz<double> entrada(2, 2, 0.25);
    entrada(1, 0) = 0.75;
    const Matriz<double> salidaOriginal = red.propagar(entrada);

    const string rutaTemp = "build/test_modelo.nwk";
    SerializadorBinario::guardar(red, rutaTemp);
    RedNeuronal redCargada = SerializadorBinario::cargar(rutaTemp);
    const Matriz<double> salidaCargada = redCargada.propagar(entrada);

    NW_ASSERT_NEAR(salidaOriginal(0, 0), salidaCargada(0, 0), 1e-6);
    NW_ASSERT_NEAR(salidaOriginal(1, 0), salidaCargada(1, 0), 1e-6);
    remove(rutaTemp.c_str());

    NW_ASSERT_THROWS(SerializadorBinario::cargar("archivo_inexistente.nwk"), ArchivoModeloInvalido);

    RedNeuronal vacia;
    NW_ASSERT_THROWS(SerializadorBinario::guardar(vacia, "vacia.nwk"), DatosInvalidos);

    cout << "[OK] test_evaluador\n";
    return 0;
}
