#ifndef NEUROWORK_DATOS_CARGADOR_CSV_H
#define NEUROWORK_DATOS_CARGADOR_CSV_H

#include "neurowork/matrix/matriz.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace std;

struct ConjuntoDatos {
    Matriz<double> entradas;
    Matriz<double> objetivos;
};

struct ParticionDatos {
    ConjuntoDatos entrenamiento;
    ConjuntoDatos prueba;
};

class CargadorCSV {
public:
    static ConjuntoDatos cargar(const string& rutaArchivo,
                                size_t numEntradas,
                                size_t numSalidas,
                                bool tieneEncabezado = true);

    static ParticionDatos dividirTrainTest(const ConjuntoDatos& datos,
                                           double proporcionEntrenamiento,
                                           uint32_t semilla = 42);

    static void normalizarEstandar(Matriz<double>& entrenamiento,
                                   Matriz<double>& prueba);
};

#endif
