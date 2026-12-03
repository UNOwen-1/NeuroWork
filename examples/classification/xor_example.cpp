#include "neurowork/neurowork.h"

#include <iomanip>
#include <iostream>
#include <memory>

using namespace std;

int main() {
    try {
        const ConjuntoDatos datos = CargadorCSV::cargar("data/xor/xor.csv", 2, 1, true);

        RedNeuronal red;
        red.agregarCapa(make_unique<CapaDensa>(2, 8, 42));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
        red.agregarCapa(make_unique<CapaDensa>(8, 1, 43));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

        Entrenador entrenador(
            Perdida(TipoPerdida::EntropiaCruzadaBinaria),
            Optimizador(0.5),
            make_unique<EjecutorSecuencial>());

        ConfiguracionEntrenamiento cfg;
        cfg.epocas = 1500;
        cfg.tamanoLote = 4;
        cfg.semilla = 42;

        const ResultadoEntrenamiento res = entrenador.entrenar(red, datos.entradas, datos.objetivos, cfg);
        const Matriz<double> pred = red.propagar(datos.entradas);
        const ResultadoClasificacion eval = Evaluador::evaluarClasificacionBinaria(red, datos.entradas, datos.objetivos, 0.5);

        cout << fixed << setprecision(4);
        cout << "Perdida final XOR: " << res.historialPerdida.back() << "\n";
        cout << "Predicciones:\n" << pred;
        cout << "Exactitud: " << eval.aciertos << "/" << eval.total << "\n";
        return 0;
    } catch (const NeuroWorkError& err) {
        cerr << "[Error NeuroWork] " << err.what() << "\n";
        return 1;
    }
}
