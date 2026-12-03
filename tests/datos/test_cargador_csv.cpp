#include "neurowork/datos/cargador_csv.h"
#include "test_runner.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

using namespace std;

namespace {

string escribirCSV(const string& nombre, const string& contenido) {
    ofstream archivo(nombre);
    archivo << contenido;
    return nombre;
}

}  // namespace

int main() {
    const string ok = escribirCSV("test_csv_ok.csv", "x1, x2 ,y\n0 , 0, 0\n0,1,1\n1,0,1\n1,1,0\n");
    const ConjuntoDatos datos = CargadorCSV::cargar(ok, 2, 1, true);
    NW_ASSERT_TRUE(datos.entradas.filas() == 4);
    NW_ASSERT_TRUE(datos.entradas.columnas() == 2);
    NW_ASSERT_NEAR(datos.objetivos(1, 0), 1.0, 1e-12);
    remove(ok.c_str());

    const string nan = escribirCSV("test_csv_nan.csv", "x1,x2,y\n0,0,nan\n1,1,0\n");
    NW_ASSERT_THROWS(CargadorCSV::cargar(nan, 2, 1, true), DatosInvalidos);
    remove(nan.c_str());

    const string inf = escribirCSV("test_csv_inf.csv", "x1,x2,y\n0,0,inf\n1,1,0\n");
    NW_ASSERT_THROWS(CargadorCSV::cargar(inf, 2, 1, true), DatosInvalidos);
    remove(inf.c_str());

    const string resto = escribirCSV("test_csv_resto.csv", "x1,x2,y\n0,0,1.5abc\n1,1,0\n");
    NW_ASSERT_THROWS(CargadorCSV::cargar(resto, 2, 1, true), DatosInvalidos);
    remove(resto.c_str());

    const string texto = escribirCSV("test_csv_texto.csv", "x1,x2,y\n0,hola,1\n1,1,0\n");
    NW_ASSERT_THROWS(CargadorCSV::cargar(texto, 2, 1, true), DatosInvalidos);
    remove(texto.c_str());

    const string vacia = escribirCSV("test_csv_celda.csv", "x1,x2,y\n0,,1\n1,1,0\n");
    NW_ASSERT_THROWS(CargadorCSV::cargar(vacia, 2, 1, true), DatosInvalidos);
    remove(vacia.c_str());

    const string columnas = escribirCSV("test_csv_cols.csv", "x1,x2,y\n0,0\n1,1,0\n");
    NW_ASSERT_THROWS(CargadorCSV::cargar(columnas, 2, 1, true), DimensionesInvalidas);
    remove(columnas.c_str());

    const string solo = escribirCSV("test_csv_solo_enc.csv", "x1,x2,y\n");
    NW_ASSERT_THROWS(CargadorCSV::cargar(solo, 2, 1, true), DatosInvalidos);
    remove(solo.c_str());

    NW_ASSERT_THROWS(CargadorCSV::cargar("csv_que_no_existe.csv", 2, 1, true), DatosInvalidos);
    NW_ASSERT_THROWS(CargadorCSV::cargar("csv_que_no_existe.csv", 0, 1, true), DimensionesInvalidas);

    cout << "[OK] test_cargador_csv\n";
    return 0;
}