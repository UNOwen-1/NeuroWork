#ifndef NEUROWORK_MATRIX_MATRIZ_H
#define NEUROWORK_MATRIX_MATRIZ_H

#include "neurowork/excepciones.h"

#include <cstddef>
#include <iomanip>
#include <ostream>
#include <sstream>

using namespace std;

template <typename T>
class Matriz {
public:
    Matriz() : filas_(0), columnas_(0), datos_(nullptr) {}

    Matriz(size_t filas, size_t columnas, const T& valorInicial = T{})
        : filas_(filas), columnas_(columnas), datos_(nullptr) {
        if ((filas_ == 0 && columnas_ != 0) || (filas_ != 0 && columnas_ == 0)) {
            throw DimensionesInvalidas("Una matriz no puede tener solo una dimension igual a cero.");
        }
        const size_t total = filas_ * columnas_;
        if (total > 0) {
            datos_ = new T[total];
            for (size_t i = 0; i < total; ++i) {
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
        const size_t total = filas_ * columnas_;
        if (total > 0) {
            datos_ = new T[total];
            for (size_t i = 0; i < total; ++i) {
                datos_[i] = otra.datos_[i];
            }
        }
    }

    Matriz& operator=(const Matriz& otra) {
        if (this == &otra) {
            return *this;
        }
        const size_t total = otra.filas_ * otra.columnas_;
        T* nuevosDatos = nullptr;
        if (total > 0) {
            nuevosDatos = new T[total];
            for (size_t i = 0; i < total; ++i) {
                nuevosDatos[i] = otra.datos_[i];
            }
        }
        delete[] datos_;
        datos_ = nuevosDatos;
        filas_ = otra.filas_;
        columnas_ = otra.columnas_;
        return *this;
    }

    size_t filas() const noexcept { return filas_; }
    size_t columnas() const noexcept { return columnas_; }
    size_t tamano() const noexcept { return filas_ * columnas_; }
    bool vacia() const noexcept { return tamano() == 0; }

    T* datos() noexcept { return datos_; }
    const T* datos() const noexcept { return datos_; }

    T& operator()(size_t fila, size_t columna) {
        validarIndices(fila, columna);
        return datos_[fila * columnas_ + columna];
    }

    const T& operator()(size_t fila, size_t columna) const {
        validarIndices(fila, columna);
        return datos_[fila * columnas_ + columna];
    }

    Matriz& operator+=(const Matriz& otra) {
        if (filas_ != otra.filas_ || columnas_ != otra.columnas_) {
            throw DimensionesInvalidas("Las matrices deben tener las mismas dimensiones para sumarse.");
        }
        const size_t total = tamano();
        for (size_t i = 0; i < total; ++i) {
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
            ostringstream oss;
            oss << "No se pueden multiplicar matrices de (" << filas_ << "x" << columnas_
                << ") y (" << otra.filas_ << "x" << otra.columnas_ << ").";
            throw DimensionesInvalidas(oss.str());
        }
        Matriz resultado(filas_, otra.columnas_, T{});
        for (size_t i = 0; i < filas_; ++i) {
            for (size_t k = 0; k < columnas_; ++k) {
                const T aik = (*this)(i, k);
                for (size_t j = 0; j < otra.columnas_; ++j) {
                    resultado(i, j) += aik * otra(k, j);
                }
            }
        }
        return resultado;
    }

    Matriz transponer() const {
        Matriz resultado(columnas_, filas_, T{});
        for (size_t i = 0; i < filas_; ++i) {
            for (size_t j = 0; j < columnas_; ++j) {
                resultado(j, i) = (*this)(i, j);
            }
        }
        return resultado;
    }

    friend ostream& operator<<(ostream& os, const Matriz& matriz) {
        os << "Matriz(" << matriz.filas_ << "x" << matriz.columnas_ << ")\n";
        for (size_t i = 0; i < matriz.filas_; ++i) {
            os << "  [";
            for (size_t j = 0; j < matriz.columnas_; ++j) {
                if (j > 0) {
                    os << ", ";
                }
                os << setw(10) << fixed << setprecision(4) << matriz(i, j);
            }
            os << "]\n";
        }
        return os;
    }

private:
    size_t filas_;
    size_t columnas_;
    T* datos_;

    void validarIndices(size_t fila, size_t columna) const {
        if (fila >= filas_ || columna >= columnas_) {
            ostringstream oss;
            oss << "Indice (" << fila << ", " << columna << ") fuera de rango para matriz ("
                << filas_ << "x" << columnas_ << ").";
            throw DimensionesInvalidas(oss.str());
        }
    }
};

#endif
