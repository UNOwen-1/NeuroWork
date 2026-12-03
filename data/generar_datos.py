import csv
import math
import os
import random


def generar_xor(ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "y"])
        w.writerows([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])


def generar_iris(ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    rng = random.Random(42)
    especies = [
        ((5.01, 3.43, 1.46, 0.25), (0.35, 0.38, 0.17, 0.11), [1, 0, 0]),
        ((5.94, 2.77, 4.26, 1.33), (0.52, 0.31, 0.47, 0.20), [0, 1, 0]),
        ((6.59, 2.97, 5.55, 2.03), (0.64, 0.32, 0.55, 0.27), [0, 0, 1]),
    ]
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sepal_len", "sepal_wid", "petal_len", "petal_wid", "c0", "c1", "c2"])
        for medias, stds, oh in especies:
            for _ in range(50):
                fila = [round(max(0.1, rng.gauss(m, s)), 2) for m, s in zip(medias, stds)]
                w.writerow(fila + oh)


def generar_cuadratica(ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y"])
        for i in range(201):
            x = -1.0 + 2.0 * i / 200.0
            y = x * x
            w.writerow([round(x, 6), round(y, 6)])


def generar_benchmark(ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    rng = random.Random(12345)
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"f{i}" for i in range(16)] + [f"t{j}" for j in range(4)])
        for _ in range(2048):
            xs = [round(rng.uniform(-1.0, 1.0), 5) for _ in range(16)]
            ts = [
                1.0 if math.sin(xs[0] + xs[1]) > 0 else 0.0,
                1.0 if (xs[2] * xs[3] + xs[4]) > 0 else 0.0,
                1.0 if (xs[5] - xs[6] + xs[7]) > 0 else 0.0,
                1.0 if (xs[8] * xs[8] + xs[9]) > 0.5 else 0.0,
            ]
            w.writerow(xs + ts)


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    generar_xor(os.path.join(base, "xor", "xor.csv"))
    generar_iris(os.path.join(base, "iris", "iris.csv"))
    generar_cuadratica(os.path.join(base, "cuadratica", "cuadratica.csv"))
    generar_benchmark(os.path.join(base, "benchmark", "benchmark.csv"))
