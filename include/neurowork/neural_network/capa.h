#ifndef NEUROWORK_NEURAL_NETWORK_CAPA_H
#define NEUROWORK_NEURAL_NETWORK_CAPA_H

#include "neurowork/matrix/matriz.h"

#include <cstddef>
#include <memory>
#include <string>

using namespace std;

class Capa {
public:
    virtual ~Capa() = default;

    virtual Matriz<double> propagar(const Matriz<double>& entrada) = 0;
    virtual Matriz<double> retropropagar(const Matriz<double>& gradSalida) = 0;
    virtual string tipo() const = 0;
    virtual unique_ptr<Capa> clonar() const = 0;

    virtual bool tieneParametros() const noexcept { return false; }
    virtual void reiniciarGradientes() {}
};

#endif
