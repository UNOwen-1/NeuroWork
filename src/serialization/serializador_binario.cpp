#include "neurowork/serialization/serializador_binario.hpp"

#include "neurowork/excepciones.hpp"

#include <fstream>

namespace neurowork {

void SerializadorBinario::guardar(const RedNeuronal& red, const std::string& rutaArchivo) {
    if (red.cantidadCapas() == 0) {
        throw DatosInvalidos("No se puede guardar una RedNeuronal vacía.");
    }
    std::ofstream archivo(rutaArchivo, std::ios::binary);
    if (!archivo.is_open()) {
        throw ArchivoModeloInvalido("No se pudo abrir el archivo para escritura: " + rutaArchivo);
    }

    // TODO(Semana 3): Escribir encabezado (kMagia, kVersionFormato), cantidad de capas,
    // tipo de cada capa, dimensiones y matrices de pesos y sesgos.
    const std::uint32_t magia = kMagia;
    const std::uint32_t version = kVersionFormato;
    archivo.write(reinterpret_cast<const char*>(&magia), sizeof(magia));
    archivo.write(reinterpret_cast<const char*>(&version), sizeof(version));
}

RedNeuronal SerializadorBinario::cargar(const std::string& rutaArchivo) {
    std::ifstream archivo(rutaArchivo, std::ios::binary);
    if (!archivo.is_open()) {
        throw ArchivoModeloInvalido("No se pudo abrir el archivo de modelo: " + rutaArchivo);
    }

    std::uint32_t magia = 0;
    std::uint32_t version = 0;
    archivo.read(reinterpret_cast<char*>(&magia), sizeof(magia));
    archivo.read(reinterpret_cast<char*>(&version), sizeof(version));

    if (!archivo || magia != kMagia || version != kVersionFormato) {
        throw ArchivoModeloInvalido("Encabezado o versión de formato binario inválida en: " + rutaArchivo);
    }

    // TODO(Semana 3): Reconstruir capas, dimensiones, pesos y sesgos desde el flujo binario.
    return RedNeuronal{};
}

}  // namespace neurowork
