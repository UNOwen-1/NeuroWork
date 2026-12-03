#include "neurowork/neurowork.h"

#include <iomanip>
#include <iostream>
#include <memory>

using namespace std;

int main() {
    try {
        const ConjuntoDatos datos = CargadorCSV::cargar("data/cuadratica/cuadratica.csv", 1, 1, true);
        const ParticionDatos particion = CargadorCSV::dividirTrainTest(datos, 0.8, 42);

        RedNeuronal red;
        red.agregarCapa(make_unique<CapaDensa>(1, 32, 42));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
        red.agregarCapa(make_unique<CapaDensa>(32, 16, 43));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
        red.agregarCapa(make_unique<CapaDensa>(16, 1, 44));

        Entrenador entrenador(
            Perdida(TipoPerdida::MSE),
            Optimizador(0.05),
            make_unique<EjecutorSecuencial>());

        ConfiguracionEntrenamiento cfg;
        cfg.epocas = 500;
        cfg.tamanoLote = 16;
        cfg.semilla = 42;

        entrenador.entrenar(red, particion.entrenamiento.entradas, particion.entrenamiento.objetivos, cfg);
        const ResultadoRegresion eval = Evaluador::evaluarRegresion(
            red, particion.prueba.entradas, particion.prueba.objetivos);

        cout << fixed << setprecision(6);
        cout << "Regresion cuadratica MSE: " << eval.mse << " | RMSE: " << eval.rmse << "\n";
        return 0;
    } catch (const NeuroWorkError& err) {
        cerr << "[Error NeuroWork] " << err.what() << "\n";
        return 1;
    }
}
