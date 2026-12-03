#include "neurowork/datos/cargador_csv.h"

#include "neurowork/excepciones.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>

using namespace std;

namespace {

double parsearCelda(const string& celda) {
    const size_t inicio = celda.find_first_not_of(" \t");
    if (inicio == string::npos) {
        throw DatosInvalidos("Celda vacia en CSV.");
    }
    const size_t fin = celda.find_last_not_of(" \t");
    const string limpia = celda.substr(inicio, fin - inicio + 1);

    double valor = 0.0;
    size_t consumidos = 0;
    try {
        valor = stod(limpia, &consumidos);
    } catch (const exception&) {
        throw DatosInvalidos("Valor no numerico en CSV: " + celda);
    }
    if (consumidos != limpia.size()) {
        throw DatosInvalidos("Valor no numerico en CSV: " + celda);
    }
    if (!isfinite(valor)) {
        throw DatosInvalidos("Valor no finito (nan o inf) en CSV: " + celda);
    }
    return valor;
}

}  // namespace

ConjuntoDatos CargadorCSV::cargar(const string& rutaArchivo,
                                  size_t numEntradas,
                                  size_t numSalidas,
                                  bool tieneEncabezado) {
    if (numEntradas == 0 || numSalidas == 0) {
        throw DimensionesInvalidas("El numero de entradas y salidas debe ser mayor que cero.");
    }

    ifstream archivo(rutaArchivo);
    if (!archivo.is_open()) {
        throw DatosInvalidos("No se pudo abrir el archivo CSV: " + rutaArchivo);
    }

    vector<vector<double>> filas;
    string linea;
    bool primeraLinea = true;
    const size_t totalColumnas = numEntradas + numSalidas;

    while (getline(archivo, linea)) {
        if (linea.empty() || linea == "\r") {
            continue;
        }
        if (!linea.empty() && linea.back() == '\r') {
            linea.pop_back();
        }
        if (primeraLinea && tieneEncabezado) {
            primeraLinea = false;
            continue;
        }
        primeraLinea = false;

        vector<double> valores;
        valores.reserve(totalColumnas);
        stringstream ss(linea);
        string celda;
        while (getline(ss, celda, ',')) {
            valores.push_back(parsearCelda(celda));
        }
        if (valores.size() != totalColumnas) {
            throw DimensionesInvalidas("Cantidad de columnas invalida en CSV: " + rutaArchivo);
        }
        filas.push_back(move(valores));
    }

    if (filas.empty()) {
        throw DatosInvalidos("El archivo CSV no contiene registros validos: " + rutaArchivo);
    }

    ConjuntoDatos conjunto;
    conjunto.entradas = Matriz<double>(filas.size(), numEntradas, 0.0);
    conjunto.objetivos = Matriz<double>(filas.size(), numSalidas, 0.0);

    for (size_t i = 0; i < filas.size(); ++i) {
        for (size_t j = 0; j < numEntradas; ++j) {
            conjunto.entradas(i, j) = filas[i][j];
        }
        for (size_t j = 0; j < numSalidas; ++j) {
            conjunto.objetivos(i, j) = filas[i][numEntradas + j];
        }
    }

    return conjunto;
}

ParticionDatos CargadorCSV::dividirTrainTest(const ConjuntoDatos& datos,
                                             double proporcionEntrenamiento,
                                             uint32_t semilla) {
    if (datos.entradas.vacia() || datos.entradas.filas() != datos.objetivos.filas()) {
        throw DimensionesInvalidas("El conjunto de datos tiene dimensiones inconsistentes.");
    }
    if (proporcionEntrenamiento <= 0.0 || proporcionEntrenamiento >= 1.0) {
        throw DatosInvalidos("La proporcion de entrenamiento debe estar entre 0 y 1.");
    }

    const size_t n = datos.entradas.filas();
    const size_t nTrain = max<size_t>(1, min<size_t>(n - 1, static_cast<size_t>(round(proporcionEntrenamiento * static_cast<double>(n)))));
    const size_t nTest = n - nTrain;

    vector<size_t> indices(n);
    iota(indices.begin(), indices.end(), 0);
    mt19937 gen(semilla);
    shuffle(indices.begin(), indices.end(), gen);

    ParticionDatos particion;
    particion.entrenamiento.entradas = Matriz<double>(nTrain, datos.entradas.columnas(), 0.0);
    particion.entrenamiento.objetivos = Matriz<double>(nTrain, datos.objetivos.columnas(), 0.0);
    particion.prueba.entradas = Matriz<double>(nTest, datos.entradas.columnas(), 0.0);
    particion.prueba.objetivos = Matriz<double>(nTest, datos.objetivos.columnas(), 0.0);

    for (size_t i = 0; i < nTrain; ++i) {
        const size_t idx = indices[i];
        for (size_t j = 0; j < datos.entradas.columnas(); ++j) {
            particion.entrenamiento.entradas(i, j) = datos.entradas(idx, j);
        }
        for (size_t j = 0; j < datos.objetivos.columnas(); ++j) {
            particion.entrenamiento.objetivos(i, j) = datos.objetivos(idx, j);
        }
    }

    for (size_t i = 0; i < nTest; ++i) {
        const size_t idx = indices[nTrain + i];
        for (size_t j = 0; j < datos.entradas.columnas(); ++j) {
            particion.prueba.entradas(i, j) = datos.entradas(idx, j);
        }
        for (size_t j = 0; j < datos.objetivos.columnas(); ++j) {
            particion.prueba.objetivos(i, j) = datos.objetivos(idx, j);
        }
    }

    return particion;
}

void CargadorCSV::normalizarEstandar(Matriz<double>& entrenamiento,
                                     Matriz<double>& prueba) {
    if (entrenamiento.vacia() || entrenamiento.columnas() != prueba.columnas()) {
        throw DimensionesInvalidas("Las matrices de entrenamiento y prueba deben tener las mismas columnas.");
    }

    const size_t n = entrenamiento.filas();
    const size_t cols = entrenamiento.columnas();

    for (size_t j = 0; j < cols; ++j) {
        double suma = 0.0;
        for (size_t i = 0; i < n; ++i) {
            suma += entrenamiento(i, j);
        }
        const double media = suma / static_cast<double>(n);

        double sumaSq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d = entrenamiento(i, j) - media;
            sumaSq += d * d;
        }
        double desv = sqrt(sumaSq / static_cast<double>(n));
        if (desv < 1e-12) {
            desv = 1.0;
        }

        for (size_t i = 0; i < n; ++i) {
            entrenamiento(i, j) = (entrenamiento(i, j) - media) / desv;
        }
        for (size_t i = 0; i < prueba.filas(); ++i) {
            prueba(i, j) = (prueba(i, j) - media) / desv;
        }
    }
}