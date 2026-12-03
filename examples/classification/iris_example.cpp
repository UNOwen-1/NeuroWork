#include "neurowork/neurowork.h"

#include <iomanip>
#include <iostream>
#include <memory>

using namespace std;

int main() {
    try {
        const ConjuntoDatos datos = CargadorCSV::cargar("data/iris/iris.csv", 4, 3, true);
        ParticionDatos particion = CargadorCSV::dividirTrainTest(datos, 0.8, 42);
        CargadorCSV::normalizarEstandar(particion.entrenamiento.entradas, particion.prueba.entradas);

        RedNeuronal red;
        red.agregarCapa(make_unique<CapaDensa>(4, 16, 42));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
        red.agregarCapa(make_unique<CapaDensa>(16, 3, 43));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

        Entrenador entrenador(
            Perdida(TipoPerdida::MSE),
            Optimizador(0.2),
            make_unique<EjecutorSecuencial>());

        ConfiguracionEntrenamiento cfg;
        cfg.epocas = 400;
        cfg.tamanoLote = 16;
        cfg.semilla = 42;

        entrenador.entrenar(red, particion.entrenamiento.entradas, particion.entrenamiento.objetivos, cfg);
        const ResultadoClasificacion eval = Evaluador::evaluarClasificacionMulticlase(
            red, particion.prueba.entradas, particion.prueba.objetivos);

        cout << fixed << setprecision(2);
        cout << "Iris prueba: " << eval.aciertos << "/" << eval.total
             << " (" << eval.exactitud * 100.0 << "%)\n";
        return 0;
    } catch (const NeuroWorkError& err) {
        cerr << "[Error NeuroWork] " << err.what() << "\n";
        return 1;
    }
}
