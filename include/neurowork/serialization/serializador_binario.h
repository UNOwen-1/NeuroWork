#ifndef NEUROWORK_SERIALIZATION_SERIALIZADOR_BINARIO_H
#define NEUROWORK_SERIALIZATION_SERIALIZADOR_BINARIO_H

#include "neurowork/neural_network/red_neuronal.h"

#include <cstdint>
#include <string>

using namespace std;

class SerializadorBinario {
public:
    static constexpr uint32_t kMagia = 0x4E574B31;
    static constexpr uint32_t kVersionFormato = 1;

    static void guardar(const RedNeuronal& red, const string& rutaArchivo);
    static RedNeuronal cargar(const string& rutaArchivo);
};

#endif
