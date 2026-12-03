#ifndef NEUROWORK_NEUROWORK_H
#define NEUROWORK_NEUROWORK_H

#include "neurowork/excepciones.h"
#include "neurowork/datos/cargador_csv.h"
#include "neurowork/matrix/matriz.h"
#include "neurowork/neural_network/capa.h"
#include "neurowork/neural_network/capa_activacion.h"
#include "neurowork/neural_network/capa_densa.h"
#include "neurowork/neural_network/red_neuronal.h"
#include "neurowork/trainer/entrenador.h"
#include "neurowork/trainer/optimizador.h"
#include "neurowork/trainer/perdida.h"
#include "neurowork/trainer/gradient_executor/ejecutor_gradientes.h"
#include "neurowork/trainer/gradient_executor/ejecutor_paralelo.h"
#include "neurowork/trainer/gradient_executor/ejecutor_secuencial.h"
#include "neurowork/evaluator/evaluador.h"
#include "neurowork/evaluator/metricas_clasificacion.h"
#include "neurowork/evaluator/metricas_regresion.h"
#include "neurowork/serialization/serializador_binario.h"

#endif
