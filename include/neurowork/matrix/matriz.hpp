#ifndef NEUROWORK_MATRIX_MATRIZ_HPP
#define NEUROWORK_MATRIX_MATRIZ_HPP

#include "neurowork/excepciones.hpp"

#include <cstddef>
#include <iomanip>
#include <ostream>
#include <sstream>

namespace neurowork {

/**
 * @brief Contenedor matricial genérico con gestión explícita de memoria dinámica.
 *
 * Implementa la regla de tres (destructor, constructor de copia y operador de
 * asignación de copia) sobre un arreglo dinámico reservado con new[]/delete[].
 */
template <typename T>
class Matriz {
public:
    Matriz() : filas_(0), columnas_(0), datos_(nullptr) {}

    Matriz(std::size_t filas, std::size_t columnas, const T& valorInicial = T{})
        : filas_(filas), columnas_(columnas), datos_(nullptr) {
        if ((filas_ == 0 && columnas_ != 0) || (filas_ != 0 && columnas_ == 0)) {
            throw DimensionesInvalidas("Una matriz no puede tener solo una dimensión igual a cero.");
        }
        const std::size_t total = filas_ * columnas_;
        if (total > 0) {
            datos_ = new T[total];
            for (std::size_t i = 0; i < total; ++i) {
                datos_[i] = valorInicial;
            }
        }
    }

    ~Matriz() {
        delete[] datos_;
        datos_ = nullptr;
    }

    Matriz(const Matriz& otra)
        : filas_(otra.filas_), columnas_(otra.columnas_), datos_(nullptr) {
        const std::size_t total = filas_ * columnas_;
        if (total > 0) {
            datos_ = new T[total];
            for (std::size_t i = 0; i < total; ++i) {
                datos_[i] = otra.datos_[i];
            }
        }
    }

    Matriz& operator=(const Matriz& otra) {
        if (this == &otra) {
            return *this;
        }
        const std::size_t total = otra.filas_ * otra.columnas_;
        T* nuevosDatos = nullptr;
        if (total > 0) {
            nuevosDatos = new T[total];
            for (std::size_t i = 0; i < total; ++i) {
                nuevosDatos[i] = otra.datos_[i];
            }
        }
        delete[] datos_;
        datos_ = nuevosDatos;
        filas_ = otra.filas_;
        columnas_ = otra.columnas_;
        return *this;
    }

    std::size_t filas() const noexcept { return filas_; }
    std::size_t columnas() const noexcept { return columnas_; }
    std::size_t tamano() const noexcept { return filas_ * columnas_; }
    bool vacia() const noexcept { return tamano() == 0; }

    T* datos() noexcept { return datos_; }
    const T* datos() const noexcept { return datos_; }

    T& operator()(std::size_t fila, std::size_t columna) {
        validarIndices(fila, columna);
        return datos_[fila * columnas_ + columna];
    }

    const T& operator()(std::size_t fila, std::size_t columna) const {
        validarIndices(fila, columna);
        return datos_[fila * columnas_ + columna];
    }

    Matriz& operator+=(const Matriz& otra) {
        if (filas_ != otra.filas_ || columnas_ != otra.columnas_) {
            throw DimensionesInvalidas("Las matrices deben tener las mismas dimensiones para sumarse.");
        }
        const std::size_t total = tamano();
        for (std::size_t i = 0; i < total; ++i) {
            datos_[i] += otra.datos_[i];
        }
        return *this;
    }

    Matriz operator+(const Matriz& otra) const {
        Matriz resultado(*this);
        resultado += otra;
        return resultado;
    }

    Matriz operator*(const Matriz& otra) const {
        if (columnas_ != otra.filas_) {
            std::ostringstream oss;
            oss << "No se pueden multiplicar matrices de (" << filas_ << "x" << columnas_
                << ") y (" << otra.filas_ << "x" << otra.columnas_ << ").";
            throw DimensionesInvalidas(oss.str());
        }
        Matriz resultado(filas_, otra.columnas_, T{});
        for (std::size_t i = 0; i < filas_; ++i) {
            for (std::size_t k = 0; k < columnas_; ++k) {
                const T aik = (*this)(i, k);
                for (std::size_t j = 0; j < otra.columnas_; ++j) {
                    resultado(i, j) += aik * otra(k, j);
                }
            }
        }
        return resultado;
    }

    Matriz transponer() const {
        Matriz resultado(columnas_, filas_, T{});
        for (std::size_t i = 0; i < filas_; ++i) {
            for (std::size_t j = 0; j < columnas_; ++j) {
                resultado(j, i) = (*this)(i, j);
            }
        }
        return resultado;
    }

    friend std::ostream& operator<<(std::ostream& os, const Matriz& matriz) {
        os << "Matriz(" << matriz.filas_ << "x" << matriz.columnas_ << ")\n";
        for (std::size_t i = 0; i < matriz.filas_; ++i) {
            os << "  [";
            for (std::size_t j = 0; j < matriz.columnas_; ++j) {
                if (j > 0) {
                    os << ", ";
                }
                os << std::setw(8) << matriz(i, j);
            }
            os << "]\n";
        }
        return os;
    }

private:
    std::size_t filas_;
    std::size_t columnas_;
    T* datos_;

    void validarIndices(std::size_t fila, std::size_t columna) const {
        if (fila >= filas_ || columna >= columnas_) {
            std::ostringstream oss;
            oss << "Índice (" << fila << ", " << columna << ") fuera de rango para matriz ("
                << filas_ << "x" << columnas_ << ").";
            throw DimensionesInvalidas(oss.str());
        }
    }
};

}  // namespace neurowork

#endif  // NEUROWORK_MATRIX_MATRIZ_HPP
