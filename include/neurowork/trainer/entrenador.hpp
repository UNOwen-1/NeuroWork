#ifndef NEUROWORK_TRAINER_ENTRENADOR_HPP
#define NEUROWORK_TRAINER_ENTRENADOR_HPP

#include "neurowork/matrix/matriz.hpp"
#include "neurowork/neural_network/red_neuronal.hpp"
#include "neurowork/trainer/gradient_executor/ejecutor_gradientes.hpp"
#include "neurowork/trainer/optimizador.hpp"
#include "neurowork/trainer/perdida.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace neurowork {

struct ConfiguracionEntrenamiento {
    std::size_t epocas = 100;
    std::size_t tamanoLote = 16;
    std::uint32_t semilla = 42;
    bool mezclar = true;
};

struct ResultadoEntrenamiento {
    std::vector<double> historialPerdida;
    double tiempoTotalMs = 0.0;
};

/**
 * @brief Coordina el ciclo de entrenamiento de una red neuronal.
 */
class Entrenador {
public:
    Entrenador(Perdida perdida,
               Optimizador optimizador,
               std::unique_ptr<EjecutorGradientes> ejecutor);

    ResultadoEntrenamiento entrenar(RedNeuronal& red,
                                    const Matriz<double>& entradas,
                                    const Matriz<double>& objetivos,
                                    const ConfiguracionEntrenamiento& configuracion = {});

private:
    Perdida perdida_;
    Optimizador optimizador_;
    std::unique_ptr<EjecutorGradientes> ejecutor_;
};

}  // namespace neurowork

#endif  // NEUROWORK_TRAINER_ENTRENADOR_HPP
