#include "neurowork/serialization/serializador_binario.h"

#include "neurowork/excepciones.h"
#include "neurowork/neural_network/capa_activacion.h"
#include "neurowork/neural_network/capa_densa.h"

#include <fstream>
#include <limits>
#include <memory>

using namespace std;

void SerializadorBinario::guardar(const RedNeuronal& red, const string& rutaArchivo) {
    if (red.cantidadCapas() == 0) {
        throw DatosInvalidos("No se puede guardar una RedNeuronal vacia.");
    }
    ofstream archivo(rutaArchivo, ios::binary);
    if (!archivo.is_open()) {
        throw ArchivoModeloInvalido("No se pudo abrir el archivo para escritura: " + rutaArchivo);
    }

    const uint32_t magia = kMagia;
    const uint32_t version = kVersionFormato;
    const uint32_t numCapas = static_cast<uint32_t>(red.cantidadCapas());

    archivo.write(reinterpret_cast<const char*>(&magia), sizeof(magia));
    archivo.write(reinterpret_cast<const char*>(&version), sizeof(version));
    archivo.write(reinterpret_cast<const char*>(&numCapas), sizeof(numCapas));

    for (const auto& capaPtr : red.capas()) {
        if (const auto* densa = dynamic_cast<const CapaDensa*>(capaPtr.get())) {
            const uint8_t tipo = 1;
            const uint64_t entradas = static_cast<uint64_t>(densa->entradas());
            const uint64_t salidas = static_cast<uint64_t>(densa->salidas());
            archivo.write(reinterpret_cast<const char*>(&tipo), sizeof(tipo));
            archivo.write(reinterpret_cast<const char*>(&entradas), sizeof(entradas));
            archivo.write(reinterpret_cast<const char*>(&salidas), sizeof(salidas));

            const streamsize bytesPesos = static_cast<streamsize>(densa->pesos().tamano() * sizeof(double));
            const streamsize bytesSesgos = static_cast<streamsize>(densa->sesgos().tamano() * sizeof(double));
            archivo.write(reinterpret_cast<const char*>(densa->pesos().datos()), bytesPesos);
            archivo.write(reinterpret_cast<const char*>(densa->sesgos().datos()), bytesSesgos);
        } else if (const auto* act = dynamic_cast<const CapaActivacion*>(capaPtr.get())) {
            const uint8_t tipo = 2;
            const uint8_t codigoAct = act->tipoActivacion() == TipoActivacion::ReLU ? 0 : 1;
            archivo.write(reinterpret_cast<const char*>(&tipo), sizeof(tipo));
            archivo.write(reinterpret_cast<const char*>(&codigoAct), sizeof(codigoAct));
        } else {
            throw ArchivoModeloInvalido("Tipo de capa no soportado en serializacion binaria.");
        }
    }

    if (!archivo.good()) {
        throw ArchivoModeloInvalido("Error de escritura al guardar el modelo en: " + rutaArchivo);
    }
}

RedNeuronal SerializadorBinario::cargar(const string& rutaArchivo) {
    ifstream archivo(rutaArchivo, ios::binary);
    if (!archivo.is_open()) {
        throw ArchivoModeloInvalido("No se pudo abrir el archivo de modelo: " + rutaArchivo);
    }

    archivo.seekg(0, ios::end);
    const streamoff tamArchivo = archivo.tellg();
    archivo.seekg(0, ios::beg);

    uint32_t magia = 0;
    uint32_t version = 0;
    uint32_t numCapas = 0;
    archivo.read(reinterpret_cast<char*>(&magia), sizeof(magia));
    archivo.read(reinterpret_cast<char*>(&version), sizeof(version));
    archivo.read(reinterpret_cast<char*>(&numCapas), sizeof(numCapas));

    if (!archivo || magia != kMagia || version != kVersionFormato || numCapas == 0) {
        throw ArchivoModeloInvalido("Encabezado o version de formato binaria invalida en: " + rutaArchivo);
    }

    RedNeuronal red;
    for (uint32_t i = 0; i < numCapas; ++i) {
        uint8_t tipo = 0;
        archivo.read(reinterpret_cast<char*>(&tipo), sizeof(tipo));
        if (!archivo) {
            throw ArchivoModeloInvalido("Archivo de modelo truncado al leer tipo de capa.");
        }

        if (tipo == 1) {
            uint64_t entradas = 0;
            uint64_t salidas = 0;
            archivo.read(reinterpret_cast<char*>(&entradas), sizeof(entradas));
            archivo.read(reinterpret_cast<char*>(&salidas), sizeof(salidas));
            if (!archivo || entradas == 0 || salidas == 0) {
                throw ArchivoModeloInvalido("Dimensiones de CapaDensa invalidas en archivo de modelo.");
            }
            const uint64_t maxDoubles = numeric_limits<uint64_t>::max() / sizeof(double);
            if (entradas >= maxDoubles || (entradas + 1) > maxDoubles / salidas) {
                throw ArchivoModeloInvalido("Dimensiones de CapaDensa fuera de rango en archivo de modelo.");
            }
            const uint64_t bytesNecesarios = salidas * (entradas + 1) * sizeof(double);
            const streamoff posActual = archivo.tellg();
            if (posActual < 0 || tamArchivo < posActual ||
                bytesNecesarios > static_cast<uint64_t>(tamArchivo - posActual)) {
                throw ArchivoModeloInvalido("Las dimensiones de CapaDensa no coinciden con el tamano del archivo de modelo.");
            }
            auto densa = make_unique<CapaDensa>(static_cast<size_t>(entradas),
                                                static_cast<size_t>(salidas),
                                                0);
            const streamsize bytesPesos = static_cast<streamsize>(densa->pesos().tamano() * sizeof(double));
            const streamsize bytesSesgos = static_cast<streamsize>(densa->sesgos().tamano() * sizeof(double));
            archivo.read(reinterpret_cast<char*>(densa->pesos().datos()), bytesPesos);
            archivo.read(reinterpret_cast<char*>(densa->sesgos().datos()), bytesSesgos);
            if (!archivo) {
                throw ArchivoModeloInvalido("Datos de pesos o sesgos incompletos en archivo de modelo.");
            }
            red.agregarCapa(move(densa));
        } else if (tipo == 2) {
            uint8_t codigoAct = 255;
            archivo.read(reinterpret_cast<char*>(&codigoAct), sizeof(codigoAct));
            if (!archivo || (codigoAct != 0 && codigoAct != 1)) {
                throw ArchivoModeloInvalido("Tipo de activacion invalido en archivo de modelo.");
            }
            const TipoActivacion act = codigoAct == 0 ? TipoActivacion::ReLU : TipoActivacion::Sigmoide;
            red.agregarCapa(make_unique<CapaActivacion>(act));
        } else {
            throw ArchivoModeloInvalido("Identificador de capa desconocido en archivo de modelo.");
        }
    }

    return red;
}