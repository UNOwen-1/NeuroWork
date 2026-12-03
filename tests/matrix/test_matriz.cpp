#include "neurowork/matrix/matriz.h"
#include "test_runner.h"

#include <iostream>
#include <sstream>

using namespace std;

int main() {
    Matriz<double> a(2, 2, 1.0);
    a(0, 1) = 2.0;
    a(1, 0) = 3.0;
    a(1, 1) = 4.0;

    Matriz<double> copia(a);
    copia(0, 0) = 99.0;
    NW_ASSERT_NEAR(a(0, 0), 1.0, 1e-12);
    NW_ASSERT_NEAR(copia(0, 0), 99.0, 1e-12);

    Matriz<double> asignada;
    asignada = a;
    asignada(1, 1) = -5.0;
    NW_ASSERT_NEAR(a(1, 1), 4.0, 1e-12);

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

    Matriz<double> transpuesta = m1.transponer();
    NW_ASSERT_TRUE(transpuesta.filas() == 3 && transpuesta.columnas() == 2);

    ostringstream oss;
    oss << a;
    NW_ASSERT_TRUE(!oss.str().empty());

    NW_ASSERT_THROWS((a + m1), DimensionesInvalidas);
    NW_ASSERT_THROWS((m1 * a), DimensionesInvalidas);
    NW_ASSERT_THROWS((a(5, 0)), DimensionesInvalidas);

    cout << "[OK] test_matriz\n";
    return 0;
}
