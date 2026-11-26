#include "neurowork/matrix/matriz.hpp"
#include "test_runner.hpp"

#include <iostream>
#include <sstream>

int main() {
    using neurowork::DimensionesInvalidas;
    using neurowork::Matriz;

    Matriz<double> a(2, 2, 1.0);
    a(0, 1) = 2.0;
    a(1, 0) = 3.0;
    a(1, 1) = 4.0;

    // Regla de tres: copia independiente
    Matriz<double> copia(a);
    copia(0, 0) = 99.0;
    NW_ASSERT_NEAR(a(0, 0), 1.0, 1e-12);
    NW_ASSERT_NEAR(copia(0, 0), 99.0, 1e-12);

    Matriz<double> asignada;
    asignada = a;
    asignada(1, 1) = -5.0;
    NW_ASSERT_NEAR(a(1, 1), 4.0, 1e-12);

    // Operadores +, += y *
    Matriz<double> b(2, 2, 2.0);
    Matriz<double> suma = a + b;
    NW_ASSERT_NEAR(suma(0, 0), 3.0, 1e-12);
    NW_ASSERT_NEAR(suma(1, 1), 6.0, 1e-12);

    suma += b;
    NW_ASSERT_NEAR(suma(0, 0), 5.0, 1e-12);

    Matriz<double> m1(2, 3, 1.0);
    Matriz<double> m2(3, 2, 2.0);
    Matriz<double> prod = m1 * m2;
    NW_ASSERT_TRUE(prod.filas() == 2 && prod.columnas() == 2);
    NW_ASSERT_NEAR(prod(0, 0), 6.0, 1e-12);

    // Operador <<
    std::ostringstream oss;
    oss << a;
    NW_ASSERT_TRUE(!oss.str().empty());

    // Validación de dimensiones
    NW_ASSERT_THROWS((a + m1), DimensionesInvalidas);
    NW_ASSERT_THROWS((m1 * a), DimensionesInvalidas);
    NW_ASSERT_THROWS((a(5, 0)), DimensionesInvalidas);

    std::cout << "[OK] test_matriz\n";
    return 0;
}
