#ifndef NEUROWORK_EXCEPCIONES_HPP
#define NEUROWORK_EXCEPCIONES_HPP

#include <stdexcept>
#include <string>

namespace neurowork {

/**
 * @brief Excepción base para errores del framework NeuroWork.
 */
class NeuroWorkError : public std::runtime_error {
public:
    explicit NeuroWorkError(const std::string& mensaje)
        : std::runtime_error(mensaje) {}
};

/**
 * @brief Error lanzado cuando las dimensiones de matrices o capas no son válidas.
 */
class DimensionesInvalidas : public NeuroWorkError {
public:
    explicit DimensionesInvalidas(const std::string& mensaje)
        : NeuroWorkError("DimensionesInvalidas: " + mensaje) {}
};

/**
 * @brief Error lanzado cuando los datos de entrada o parámetros son inválidos.
 */
class DatosInvalidos : public NeuroWorkError {
public:
    explicit DatosInvalidos(const std::string& mensaje)
        : NeuroWorkError("DatosInvalidos: " + mensaje) {}
};

/**
 * @brief Error lanzado al guardar o cargar un archivo binario de modelo inválido.
 */
class ArchivoModeloInvalido : public NeuroWorkError {
public:
    explicit ArchivoModeloInvalido(const std::string& mensaje)
        : NeuroWorkError("ArchivoModeloInvalido: " + mensaje) {}
};

}  // namespace neurowork

#endif  // NEUROWORK_EXCEPCIONES_HPP
