#ifndef NEUROWORK_SERIALIZATION_SERIALIZADOR_BINARIO_HPP
#define NEUROWORK_SERIALIZATION_SERIALIZADOR_BINARIO_HPP

#include "neurowork/neural_network/red_neuronal.hpp"

#include <cstdint>
#include <string>

namespace neurowork {

/**
 * @brief Serializa y deserializa la arquitectura y parámetros de una RedNeuronal en binario.
 */
class SerializadorBinario {
public:
    static constexpr std::uint32_t kMagia = 0x4E574B31;  // "NWK1"
    static constexpr std::uint32_t kVersionFormato = 1;

    static void guardar(const RedNeuronal& red, const std::string& rutaArchivo);
    static RedNeuronal cargar(const std::string& rutaArchivo);
};

}  // namespace neurowork

#endif  // NEUROWORK_SERIALIZATION_SERIALIZADOR_BINARIO_HPP
