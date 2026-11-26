#include "neurowork/neural_network/capa_densa.hpp"
#include "neurowork/neural_network/red_neuronal.hpp"
#include "neurowork/trainer/entrenador.hpp"
#include "neurowork/trainer/gradient_executor/ejecutor_paralelo.hpp"
#include "neurowork/trainer/gradient_executor/ejecutor_secuencial.hpp"
#include "test_runner.hpp"

#include <iostream>
#include <memory>

int main() {
    using namespace neurowork;

    RedNeuronal red;
    red.agregarCapa(std::make_unique<CapaDensa>(2, 1, 7));

    Matriz<double> entradas(4, 2, 1.0);
    Matriz<double> objetivos(4, 1, 0.0);

    Entrenador entrenadorSeq(
        Perdida(TipoPerdida::MSE),
        Optimizador(0.05),
        std::make_unique<EjecutorSecuencial>());

    ConfiguracionEntrenamiento cfg;
    cfg.epocas = 3;
    cfg.tamanoLote = 2;
    const ResultadoEntrenamiento resSeq = entrenadorSeq.entrenar(red, entradas, objetivos, cfg);
    NW_ASSERT_TRUE(resSeq.historialPerdida.size() == 3);

    Entrenador entrenadorPar(
        Perdida(TipoPerdida::MSE),
        Optimizador(0.05),
        std::make_unique<EjecutorParalelo>(2));

    const ResultadoEntrenamiento resPar = entrenadorPar.entrenar(red, entradas, objetivos, cfg);
    NW_ASSERT_TRUE(resPar.historialPerdida.size() == 3);

    NW_ASSERT_THROWS(Optimizador(0.0), DatosInvalidos);
    NW_ASSERT_THROWS(EjecutorParalelo(0), DatosInvalidos);

    std::cout << "[OK] test_entrenador\n";
    return 0;
}
