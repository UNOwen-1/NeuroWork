#include "neurowork/neural_network/capa_activacion.h"
#include "neurowork/neural_network/capa_densa.h"
#include "neurowork/neural_network/red_neuronal.h"
#include "neurowork/trainer/entrenador.h"
#include "neurowork/trainer/gradient_executor/ejecutor_paralelo.h"
#include "neurowork/trainer/gradient_executor/ejecutor_secuencial.h"
#include "test_runner.h"

#include <iostream>
#include <memory>

using namespace std;

int main() {
    RedNeuronal redSeq;
    redSeq.agregarCapa(make_unique<CapaDensa>(2, 8, 42));
    redSeq.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
    redSeq.agregarCapa(make_unique<CapaDensa>(8, 1, 43));
    redSeq.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

    RedNeuronal redPar = redSeq.clonar();

    Matriz<double> entradas(4, 2, 0.0);
    entradas(1, 1) = 1.0;
    entradas(2, 0) = 1.0;
    entradas(3, 0) = 1.0;
    entradas(3, 1) = 1.0;

    Matriz<double> objetivos(4, 1, 0.0);
    objetivos(1, 0) = 1.0;
    objetivos(2, 0) = 1.0;

    Perdida perdida(TipoPerdida::EntropiaCruzadaBinaria);
    EjecutorSecuencial execSeq;
    EjecutorParalelo execPar(2);

    const double lossSeq = execSeq.calcularGradientes(redSeq, perdida, entradas, objetivos);
    const double lossPar = execPar.calcularGradientes(redPar, perdida, entradas, objetivos);
    NW_ASSERT_NEAR(lossSeq, lossPar, 1e-12);

    const auto* dSeq = dynamic_cast<const CapaDensa*>(&redSeq.capa(0));
    const auto* dPar = dynamic_cast<const CapaDensa*>(&redPar.capa(0));
    NW_ASSERT_TRUE(dSeq != nullptr && dPar != nullptr);
    for (size_t i = 0; i < dSeq->gradientePesos().filas(); ++i) {
        for (size_t j = 0; j < dSeq->gradientePesos().columnas(); ++j) {
            NW_ASSERT_NEAR(dSeq->gradientePesos()(i, j), dPar->gradientePesos()(i, j), 1e-12);
        }
    }

    Entrenador entrenador(
        Perdida(TipoPerdida::EntropiaCruzadaBinaria),
        Optimizador(0.5),
        make_unique<EjecutorSecuencial>());

    ConfiguracionEntrenamiento cfg;
    cfg.epocas = 800;
    cfg.tamanoLote = 4;
    cfg.semilla = 42;
    cfg.mezclar = true;

    const ResultadoEntrenamiento res = entrenador.entrenar(redSeq, entradas, objetivos, cfg);
    NW_ASSERT_TRUE(res.historialPerdida.size() == 800);
    NW_ASSERT_TRUE(res.historialPerdida.back() < 0.05);

    NW_ASSERT_THROWS(Optimizador(0.0), DatosInvalidos);
    NW_ASSERT_THROWS(EjecutorParalelo(0), DatosInvalidos);

    cout << "[OK] test_entrenador\n";
    return 0;
}
