#ifndef NEUROWORK_NEUROWORK_HPP
#define NEUROWORK_NEUROWORK_HPP

#include "neurowork/excepciones.hpp"
#include "neurowork/matrix/matriz.hpp"
#include "neurowork/neural_network/capa.hpp"
#include "neurowork/neural_network/capa_activacion.hpp"
#include "neurowork/neural_network/capa_densa.hpp"
#include "neurowork/neural_network/red_neuronal.hpp"
#include "neurowork/trainer/entrenador.hpp"
#include "neurowork/trainer/optimizador.hpp"
#include "neurowork/trainer/perdida.hpp"
#include "neurowork/trainer/gradient_executor/ejecutor_gradientes.hpp"
#include "neurowork/trainer/gradient_executor/ejecutor_paralelo.hpp"
#include "neurowork/trainer/gradient_executor/ejecutor_secuencial.hpp"
#include "neurowork/evaluator/evaluador.hpp"
#include "neurowork/evaluator/metricas_clasificacion.hpp"
#include "neurowork/evaluator/metricas_regresion.hpp"
#include "neurowork/serialization/serializador_binario.hpp"

#endif  // NEUROWORK_NEUROWORK_HPP
