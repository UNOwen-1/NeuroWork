#ifndef NEUROWORK_TRAINER_ENTRENADOR_H
#define NEUROWORK_TRAINER_ENTRENADOR_H

#include "neurowork/matrix/matriz.h"
#include "neurowork/neural_network/red_neuronal.h"
#include "neurowork/trainer/gradient_executor/ejecutor_gradientes.h"
#include "neurowork/trainer/optimizador.h"
#include "neurowork/trainer/perdida.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

using namespace std;

struct ConfiguracionEntrenamiento {
    size_t epocas = 100;
    size_t tamanoLote = 16;
    uint32_t semilla = 42;
    bool mezclar = true;
};

struct ResultadoEntrenamiento {
    vector<double> historialPerdida;
    double tiempoTotalMs = 0.0;
};

class Entrenador {
public:
    Entrenador(Perdida perdida,
               Optimizador optimizador,
               unique_ptr<EjecutorGradientes> ejecutor);

    ResultadoEntrenamiento entrenar(RedNeuronal& red,
                                    const Matriz<double>& entradas,
                                    const Matriz<double>& objetivos,
                                    const ConfiguracionEntrenamiento& configuracion = {});

private:
    Perdida perdida_;
    Optimizador optimizador_;
    unique_ptr<EjecutorGradientes> ejecutor_;
};

#endif
