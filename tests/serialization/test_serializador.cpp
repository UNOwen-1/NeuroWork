#include "neurowork/neural_network/capa_activacion.h"
#include "neurowork/neural_network/capa_densa.h"
#include "neurowork/serialization/serializador_binario.h"
#include "test_runner.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>

using namespace std;

namespace {

void escribirEncabezado(ofstream& f, uint32_t numCapas) {
    const uint32_t magia = SerializadorBinario::kMagia;
    const uint32_t version = SerializadorBinario::kVersionFormato;
    f.write(reinterpret_cast<const char*>(&magia), sizeof(magia));
    f.write(reinterpret_cast<const char*>(&version), sizeof(version));
    f.write(reinterpret_cast<const char*>(&numCapas), sizeof(numCapas));
}

}  // namespace

int main() {
    RedNeuronal red;
    red.agregarCapa(make_unique<CapaDensa>(3, 4, 1));
    red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::ReLU));
    red.agregarCapa(make_unique<CapaDensa>(4, 2, 2));
    red.agregarCapa(make_unique<CapaActivacion>(TipoActivacion::Sigmoide));

    Matriz<double> entrada(2, 3, 0.5);
    entrada(1, 2) = -1.0;
    const Matriz<double> esperada = red.propagar(entrada);

    const string ruta = "test_serializador_ok.nwk";
    SerializadorBinario::guardar(red, ruta);
    RedNeuronal cargada = SerializadorBinario::cargar(ruta);
    NW_ASSERT_TRUE(cargada.cantidadCapas() == 4);
    const Matriz<double> obtenida = cargada.propagar(entrada);
    for (size_t i = 0; i < esperada.filas(); ++i) {
        for (size_t j = 0; j < esperada.columnas(); ++j) {
            NW_ASSERT_NEAR(esperada(i, j), obtenida(i, j), 1e-12);
        }
    }

    const string vacio = "test_serializador_vacio.nwk";
    { ofstream f(vacio, ios::binary); }
    NW_ASSERT_THROWS(SerializadorBinario::cargar(vacio), ArchivoModeloInvalido);
    remove(vacio.c_str());

    const string basura = "test_serializador_basura.nwk";
    { ofstream f(basura, ios::binary); f << "esto no es un modelo valido"; }
    NW_ASSERT_THROWS(SerializadorBinario::cargar(basura), ArchivoModeloInvalido);
    remove(basura.c_str());

    const string truncado = "test_serializador_trunc.nwk";
    {
        ifstream in(ruta, ios::binary);
        const string bytes((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
        ofstream out(truncado, ios::binary);
        out.write(bytes.data(), static_cast<streamsize>(bytes.size() / 2));
    }
    NW_ASSERT_THROWS(SerializadorBinario::cargar(truncado), ArchivoModeloInvalido);
    remove(truncado.c_str());

    const string gigante = "test_serializador_gigante.nwk";
    {
        ofstream f(gigante, ios::binary);
        escribirEncabezado(f, 1);
        const uint8_t tipo = 1;
        const uint64_t dim = 1ULL << 40;
        f.write(reinterpret_cast<const char*>(&tipo), sizeof(tipo));
        f.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        f.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }
    NW_ASSERT_THROWS(SerializadorBinario::cargar(gigante), ArchivoModeloInvalido);
    remove(gigante.c_str());

    const string desbordado = "test_serializador_overflow.nwk";
    {
        ofstream f(desbordado, ios::binary);
        escribirEncabezado(f, 1);
        const uint8_t tipo = 1;
        const uint64_t dim = 1ULL << 63;
        f.write(reinterpret_cast<const char*>(&tipo), sizeof(tipo));
        f.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        f.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }
    NW_ASSERT_THROWS(SerializadorBinario::cargar(desbordado), ArchivoModeloInvalido);
    remove(desbordado.c_str());

    remove(ruta.c_str());
    cout << "[OK] test_serializador\n";
    return 0;
}