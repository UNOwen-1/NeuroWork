#ifndef NEUROWORK_TEST_RUNNER_HPP
#define NEUROWORK_TEST_RUNNER_HPP

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#define NW_ASSERT_TRUE(cond)                                                     \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::ostringstream oss;                                              \
            oss << "Fallo en aserción (" << #cond << ") en " << __FILE__ << ":" \
                << __LINE__;                                                     \
            throw std::runtime_error(oss.str());                                 \
        }                                                                        \
    } while (false)

#define NW_ASSERT_NEAR(a, b, tol)                                                \
    do {                                                                         \
        const double va = static_cast<double>(a);                                \
        const double vb = static_cast<double>(b);                                \
        if (std::fabs(va - vb) > (tol)) {                                        \
            std::ostringstream oss;                                              \
            oss << "Fallo NW_ASSERT_NEAR: " << va << " vs " << vb << " (tol="    \
                << (tol) << ") en " << __FILE__ << ":" << __LINE__;              \
            throw std::runtime_error(oss.str());                                 \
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
            std::ostringstream oss;                                              \
            oss << "Se esperaba excepción " << #ExcType << " en " << __FILE__    \
                << ":" << __LINE__;                                              \
            throw std::runtime_error(oss.str());                                 \
        }                                                                        \
    } while (false)

#endif  // NEUROWORK_TEST_RUNNER_HPP
