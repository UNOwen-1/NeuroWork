#include "neurowork/neurowork.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

using namespace std;

constexpr unsigned long long kMaximoEntero = 10000000ULL;

struct RutasModelo {
    string guardar;
    string cargar;
};

void imprimirUso() {
    cout << "NeuroWork - Framework ligero de redes neuronales en C++\n"
         << "Uso:\n"
         << "  neurowork_app [--experimento xor|iris|cuadratica|benchmark|todos]\n"
         << "                [--datos RUTA] [--epocas N] [--lote N]\n"
         << "                [--guardar RUTA | --cargar RUTA]\n"
         << "\n"
         << "  --guardar RUTA  guarda el modelo entrenado (xor, iris, cuadratica)\n"
         << "  --cargar RUTA   carga un modelo y lo evalua sin reentrenar\n";
}

size_t parsearEnteroPositivo(const string& texto, const string& opcion) {
    if (texto.empty() || texto.find_first_not_of("0123456789") != string::npos) {
        throw DatosInvalidos("El valor de " + opcion + " debe ser un entero positivo (se recibio: '" + texto + "').");
    }
    unsigned long long valor = 0;
    try {
        valor = stoull(texto);
    } catch (const exception&) {
        throw DatosInvalidos("El valor de " + opcion + " esta fuera de rango: " + texto);
    }
    if (valor == 0) {
        throw DatosInvalidos("El valor de " + opcion + " debe ser mayor que cero.");
    }
    if (valor > kMaximoEntero) {
        throw DatosInvalidos("El valor de " + opcion + " no puede superar " + to_string(kMaximoEntero) + ".");
    }
    return static_cast<size_t>(valor);
}

double guardarYVerificar(RedNeuronal& red, const Matriz<double>& entradas, const string& ruta) {
    const Matriz<double> original = red.propagar(entradas);
    SerializadorBinario::guardar(red, ruta);
    RedNeuronal recargada = SerializadorBinario::cargar(ruta);
    const Matriz<double> salidaRecargada = recargada.propagar(entradas);
    double maxDiff = 0.0;
    for (size_t i = 0; i < original.filas(); ++i) {
        for (size_t j = 0; j < original.columnas(); ++j) {
            maxDiff = max(maxDiff, fabs(original(i, j) - salidaRecargada(i, j)));
        }
    }
    return maxDiff;
}

void imprimirPersistencia(double maxDiff, const string& rutaConservada) {
    cout << scientific << setprecision(3)
         << "Persistencia binaria verificada (diferencia maxima: " << maxDiff << ")\n";
    cout << fixed;
    if (!rutaConservada.empty()) {
        cout << "Modelo guardado en: " << rutaConservada << "\n";
    }
}

void ejecutarXOR(const string& rutaDatos, size_t epocas, const RutasModelo& rutas) {
    const ConjuntoDatos datos = CargadorCSV::cargar(rutaDatos, 2, 1, true);
    const bool cargado = !rutas.cargar.empty();

    ConfiguracionEntrenamiento cfg;
    cfg.epocas = epocas;
    cfg.tamanoLote = 4;
    cfg.semilla = 42;
    cfg.mezclar = true;

    RedNeuronal red;
    ResultadoEntrenamiento res;
    if (cargado) {
        red = SerializadorBinario::cargar(rutas.cargar);
    } else {
        red.agregarCapa(make_unique<CapaDensa>(2, 8, 42));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
        red.agregarCapa(make_unique<CapaDensa>(8, 1, 43));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

        Entrenador entrenador(
            Perdida(TipoPerdida::EntropiaCruzadaBinaria),
            Optimizador(0.5),
            make_unique<EjecutorSecuencial>());
        res = entrenador.entrenar(red, datos.entradas, datos.objetivos, cfg);
    }

    const Matriz<double> pred = red.propagar(datos.entradas);
    const ResultadoClasificacion eval = Evaluador::evaluarClasificacionBinaria(red, datos.entradas, datos.objetivos, 0.5);

    cout << "\n=== Experimento XOR ===\n";
    cout << fixed << setprecision(6);
    if (cargado) {
        cout << "Modelo cargado desde: " << rutas.cargar << " (sin reentrenar)\n";
    } else {
        cout << "Semilla: " << cfg.semilla << " | Epocas: " << cfg.epocas << " | Tasa: 0.5\n";
        cout << "Perdida inicial: " << res.historialPerdida.front()
             << " -> Perdida final: " << res.historialPerdida.back() << "\n";
    }
    for (size_t i = 0; i < datos.entradas.filas(); ++i) {
        cout << "  (" << static_cast<int>(datos.entradas(i, 0)) << ", "
             << static_cast<int>(datos.entradas(i, 1)) << ") -> pred: "
             << setprecision(4) << pred(i, 0)
             << " | clase: " << (pred(i, 0) >= 0.5 ? 1 : 0)
             << " | esperado: " << static_cast<int>(datos.objetivos(i, 0)) << "\n";
    }
    cout << "Exactitud XOR: " << eval.aciertos << "/" << eval.total
         << " (" << setprecision(2) << eval.exactitud * 100.0 << "%)\n";

    if (!cargado) {
        const bool conservar = !rutas.guardar.empty();
        const string rutaModelo = conservar ? rutas.guardar : "modelo_xor_tmp.nwk";
        const double maxDiff = guardarYVerificar(red, datos.entradas, rutaModelo);
        if (!conservar) {
            remove(rutaModelo.c_str());
        }
        imprimirPersistencia(maxDiff, conservar ? rutaModelo : "");
    }
}

void ejecutarIris(const string& rutaDatos, size_t epocas, size_t tamLote, const RutasModelo& rutas) {
    const ConjuntoDatos datos = CargadorCSV::cargar(rutaDatos, 4, 3, true);
    ParticionDatos particion = CargadorCSV::dividirTrainTest(datos, 0.8, 42);
    CargadorCSV::normalizarEstandar(particion.entrenamiento.entradas, particion.prueba.entradas);
    const bool cargado = !rutas.cargar.empty();

    ConfiguracionEntrenamiento cfg;
    cfg.epocas = epocas;
    cfg.tamanoLote = tamLote;
    cfg.semilla = 42;
    cfg.mezclar = true;

    RedNeuronal red;
    ResultadoEntrenamiento res;
    if (cargado) {
        red = SerializadorBinario::cargar(rutas.cargar);
    } else {
        red.agregarCapa(make_unique<CapaDensa>(4, 16, 42));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
        red.agregarCapa(make_unique<CapaDensa>(16, 3, 43));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

        Entrenador entrenador(
            Perdida(TipoPerdida::MSE),
            Optimizador(0.2),
            make_unique<EjecutorSecuencial>());
        res = entrenador.entrenar(
            red, particion.entrenamiento.entradas, particion.entrenamiento.objetivos, cfg);
    }

    const ResultadoClasificacion evalTrain = Evaluador::evaluarClasificacionMulticlase(
        red, particion.entrenamiento.entradas, particion.entrenamiento.objetivos);
    const ResultadoClasificacion evalTest = Evaluador::evaluarClasificacionMulticlase(
        red, particion.prueba.entradas, particion.prueba.objetivos);

    cout << "\n=== Experimento Iris ===\n";
    cout << "Particion: 80% entrenamiento (" << particion.entrenamiento.entradas.filas()
         << ") / 20% prueba (" << particion.prueba.entradas.filas()
         << ") | Semilla: " << cfg.semilla << "\n";
    cout << fixed << setprecision(6);
    if (cargado) {
        cout << "Modelo cargado desde: " << rutas.cargar << " (sin reentrenar)\n";
    } else {
        cout << "Perdida inicial: " << res.historialPerdida.front()
             << " -> Perdida final: " << res.historialPerdida.back() << "\n";
    }
    cout << setprecision(2)
         << "Exactitud entrenamiento: " << evalTrain.aciertos << "/" << evalTrain.total
         << " (" << evalTrain.exactitud * 100.0 << "%)\n"
         << "Exactitud prueba:        " << evalTest.aciertos << "/" << evalTest.total
         << " (" << evalTest.exactitud * 100.0 << "%)\n";

    if (!cargado && !rutas.guardar.empty()) {
        const double maxDiff = guardarYVerificar(red, particion.prueba.entradas, rutas.guardar);
        imprimirPersistencia(maxDiff, rutas.guardar);
    }
}

void ejecutarCuadratica(const string& rutaDatos, size_t epocas, size_t tamLote, const RutasModelo& rutas) {
    const ConjuntoDatos datos = CargadorCSV::cargar(rutaDatos, 1, 1, true);
    const ParticionDatos particion = CargadorCSV::dividirTrainTest(datos, 0.8, 42);
    const bool cargado = !rutas.cargar.empty();

    ConfiguracionEntrenamiento cfg;
    cfg.epocas = epocas;
    cfg.tamanoLote = tamLote;
    cfg.semilla = 42;
    cfg.mezclar = true;

    RedNeuronal red;
    ResultadoEntrenamiento res;
    if (cargado) {
        red = SerializadorBinario::cargar(rutas.cargar);
    } else {
        red.agregarCapa(make_unique<CapaDensa>(1, 32, 42));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
        red.agregarCapa(make_unique<CapaDensa>(32, 16, 43));
        red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
        red.agregarCapa(make_unique<CapaDensa>(16, 1, 44));

        Entrenador entrenador(
            Perdida(TipoPerdida::MSE),
            Optimizador(0.05),
            make_unique<EjecutorSecuencial>());
        res = entrenador.entrenar(
            red, particion.entrenamiento.entradas, particion.entrenamiento.objetivos, cfg);
    }

    const ResultadoRegresion evalTest = Evaluador::evaluarRegresion(
        red, particion.prueba.entradas, particion.prueba.objetivos);

    cout << "\n=== Experimento Regresion Cuadratica (y = x^2) ===\n";
    cout << fixed << setprecision(6);
    if (cargado) {
        cout << "Modelo cargado desde: " << rutas.cargar << " (sin reentrenar)\n";
    } else {
        cout << "Semilla: " << cfg.semilla << " | Epocas: " << cfg.epocas << "\n"
             << "Perdida inicial: " << res.historialPerdida.front()
             << " -> Perdida final: " << res.historialPerdida.back() << "\n";
    }
    cout << "MSE en prueba:  " << evalTest.mse << "\n"
         << "RMSE en prueba: " << evalTest.rmse << "\n";

    if (!cargado && !rutas.guardar.empty()) {
        const double maxDiff = guardarYVerificar(red, particion.prueba.entradas, rutas.guardar);
        imprimirPersistencia(maxDiff, rutas.guardar);
    }
}

void ejecutarBenchmark(const string& rutaDatos, size_t epocas, size_t tamLote) {
    const ConjuntoDatos datos = CargadorCSV::cargar(rutaDatos, 16, 4, true);

    RedNeuronal base;
    base.agregarCapa(make_unique<CapaDensa>(16, 128, 42));
    base.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
    base.agregarCapa(make_unique<CapaDensa>(128, 64, 43));
    base.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
    base.agregarCapa(make_unique<CapaDensa>(64, 4, 44));
    base.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

    ConfiguracionEntrenamiento cfg;
    cfg.epocas = epocas;
    cfg.tamanoLote = tamLote;
    cfg.semilla = 42;
    cfg.mezclar = false;

    cout << "\n=== Benchmark Secuencial vs Paralelo ===\n";
    cout << "Muestras: " << datos.entradas.filas()
         << " | Arquitectura: 16-128-64-4 | Epocas: " << cfg.epocas
         << " | Lote: " << cfg.tamanoLote << " | Semilla: " << cfg.semilla << "\n\n";

    cout << left << setw(14) << "Modalidad"
         << right << setw(8) << "Hilos"
         << setw(16) << "Tiempo (ms)"
         << setw(16) << "Perdida"
         << setw(12) << "Speedup" << "\n";
    cout << string(66, '-') << "\n";

    double tiempoSecuencial = 0.0;
    {
        RedNeuronal redSeq = base.clonar();
        Entrenador ent(Perdida(TipoPerdida::MSE), Optimizador(0.05), make_unique<EjecutorSecuencial>());
        const ResultadoEntrenamiento r = ent.entrenar(redSeq, datos.entradas, datos.objetivos, cfg);
        tiempoSecuencial = r.tiempoTotalMs;
        cout << left << setw(14) << "Secuencial"
             << right << setw(8) << 1
             << setw(16) << fixed << setprecision(2) << r.tiempoTotalMs
             << setw(16) << setprecision(6) << r.historialPerdida.back()
             << setw(12) << setprecision(2) << 1.00 << "\n";
    }

    const size_t listaHilos[] = {1, 2, 4};
    for (size_t h : listaHilos) {
        RedNeuronal redPar = base.clonar();
        Entrenador ent(Perdida(TipoPerdida::MSE), Optimizador(0.05), make_unique<EjecutorParalelo>(h));
        const ResultadoEntrenamiento r = ent.entrenar(redPar, datos.entradas, datos.objetivos, cfg);
        const double speedup = r.tiempoTotalMs > 0.0 ? (tiempoSecuencial / r.tiempoTotalMs) : 0.0;
        cout << left << setw(14) << "Paralelo"
             << right << setw(8) << h
             << setw(16) << fixed << setprecision(2) << r.tiempoTotalMs
             << setw(16) << setprecision(6) << r.historialPerdida.back()
             << setw(12) << setprecision(2) << speedup << "\n";
    }
}

int main(int argc, char* argv[]) {
    try {
        string experimento = "todos";
        string rutaDatos;
        RutasModelo rutas;
        size_t epocasCustom = 0;
        size_t loteCustom = 0;
        bool epocasDada = false;
        bool loteDado = false;

        for (int i = 1; i < argc; ++i) {
            const string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                imprimirUso();
                return 0;
            }
            if (arg == "--experimento" && i + 1 < argc) {
                experimento = argv[++i];
            } else if (arg == "--datos" && i + 1 < argc) {
                rutaDatos = argv[++i];
            } else if (arg == "--epocas" && i + 1 < argc) {
                epocasCustom = parsearEnteroPositivo(argv[++i], "--epocas");
                epocasDada = true;
            } else if (arg == "--lote" && i + 1 < argc) {
                loteCustom = parsearEnteroPositivo(argv[++i], "--lote");
                loteDado = true;
            } else if (arg == "--guardar" && i + 1 < argc) {
                rutas.guardar = argv[++i];
            } else if (arg == "--cargar" && i + 1 < argc) {
                rutas.cargar = argv[++i];
            } else {
                throw DatosInvalidos("Argumento no reconocido o incompleto: " + arg);
            }
        }

        const bool usaModelo = !rutas.guardar.empty() || !rutas.cargar.empty();
        if (!rutas.guardar.empty() && !rutas.cargar.empty()) {
            throw DatosInvalidos("--guardar y --cargar no se pueden usar juntos.");
        }
        if (!rutas.cargar.empty() && (epocasDada || loteDado)) {
            throw DatosInvalidos("--epocas y --lote no aplican con --cargar porque no se reentrena.");
        }
        if (experimento == "benchmark" && usaModelo) {
            throw DatosInvalidos("--guardar y --cargar no aplican al experimento benchmark.");
        }
        if (experimento == "todos" && (usaModelo || !rutaDatos.empty() || epocasDada || loteDado)) {
            throw DatosInvalidos("El experimento 'todos' usa parametros fijos: no admite --datos, --epocas, --lote, --guardar ni --cargar.");
        }
        if (experimento == "xor" && loteDado) {
            cerr << "[Aviso] --lote no aplica al experimento xor (usa lote fijo de 4).\n";
        }

        if (experimento == "xor") {
            ejecutarXOR(rutaDatos.empty() ? "data/xor/xor.csv" : rutaDatos,
                        epocasDada ? epocasCustom : 1500, rutas);
        } else if (experimento == "iris") {
            ejecutarIris(rutaDatos.empty() ? "data/iris/iris.csv" : rutaDatos,
                         epocasDada ? epocasCustom : 400,
                         loteDado ? loteCustom : 16, rutas);
        } else if (experimento == "cuadratica") {
            ejecutarCuadratica(rutaDatos.empty() ? "data/cuadratica/cuadratica.csv" : rutaDatos,
                               epocasDada ? epocasCustom : 500,
                               loteDado ? loteCustom : 16, rutas);
        } else if (experimento == "benchmark") {
            ejecutarBenchmark(rutaDatos.empty() ? "data/benchmark/benchmark.csv" : rutaDatos,
                              epocasDada ? epocasCustom : 15,
                              loteDado ? loteCustom : 2048);
        } else if (experimento == "todos") {
            const RutasModelo ninguna;
            ejecutarXOR("data/xor/xor.csv", 1500, ninguna);
            ejecutarIris("data/iris/iris.csv", 400, 16, ninguna);
            ejecutarCuadratica("data/cuadratica/cuadratica.csv", 500, 16, ninguna);
            ejecutarBenchmark("data/benchmark/benchmark.csv", 15, 2048);
        } else {
            throw DatosInvalidos("Experimento desconocido: " + experimento);
        }

        return 0;
    } catch (const NeuroWorkError& err) {
        cerr << "[Error NeuroWork] " << err.what() << "\n";
        return 1;
    } catch (const exception& err) {
        cerr << "[Error inesperado] " << err.what() << "\n";
        return 1;
    }
}