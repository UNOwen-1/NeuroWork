#ifndef NEUROWORK_EXCEPCIONES_H
#define NEUROWORK_EXCEPCIONES_H

#include <stdexcept>
#include <string>

using namespace std;

class NeuroWorkError : public runtime_error {
public:
    explicit NeuroWorkError(const string& mensaje)
        : runtime_error(mensaje) {}
};

class DimensionesInvalidas : public NeuroWorkError {
public:
    explicit DimensionesInvalidas(const string& mensaje)
        : NeuroWorkError("DimensionesInvalidas: " + mensaje) {}
};

class DatosInvalidos : public NeuroWorkError {
public:
    explicit DatosInvalidos(const string& mensaje)
        : NeuroWorkError("DatosInvalidos: " + mensaje) {}
};

class ArchivoModeloInvalido : public NeuroWorkError {
public:
    explicit ArchivoModeloInvalido(const string& mensaje)
        : NeuroWorkError("ArchivoModeloInvalido: " + mensaje) {}
};

#endif
