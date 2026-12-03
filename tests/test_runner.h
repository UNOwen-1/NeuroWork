#ifndef NEUROWORK_TEST_RUNNER_H
#define NEUROWORK_TEST_RUNNER_H

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace std;

#define NW_ASSERT_TRUE(cond)                                                     \
    do {                                                                         \
        if (!(cond)) {                                                           \
            ostringstream oss;                                                   \
            oss << "Fallo en asercion (" << #cond << ") en " << __FILE__ << ":"  \
                << __LINE__;                                                     \
            throw runtime_error(oss.str());                                      \
        }                                                                        \
    } while (false)

#define NW_ASSERT_NEAR(a, b, tol)                                                \
    do {                                                                         \
        const double va = static_cast<double>(a);                                \
        const double vb = static_cast<double>(b);                                \
        if (fabs(va - vb) > (tol)) {                                             \
            ostringstream oss;                                                   \
            oss << "Fallo NW_ASSERT_NEAR: " << va << " vs " << vb << " (tol="    \
                << (tol) << ") en " << __FILE__ << ":" << __LINE__;              \
            throw runtime_error(oss.str());                                      \
        }                                                                        \
    } while (false)

#define NW_ASSERT_THROWS(expr, ExcType)                                          \
    do {                                                                         \
        bool lanzado = false;                                                    \
        try {                                                                    \
            expr;                                                                \
        } catch (const ExcType&) {                                               \
            lanzado = true;                                                      \
        }                                                                        \
        if (!lanzado) {                                                          \
            ostringstream oss;                                                   \
            oss << "Se esperaba excepcion " << #ExcType << " en " << __FILE__    \
                << ":" << __LINE__;                                              \
            throw runtime_error(oss.str());                                      \
        }                                                                        \
    } while (false)

#endif
