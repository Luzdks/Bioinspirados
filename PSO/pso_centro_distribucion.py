"""
MA2015 - Diseño de algoritmos matemáticos bioinspirados
Enjambre de Partículas (PSO): ubicación de un centro de distribución

Problema (Weber ponderado):
    min f(x, y) = sum_j d_j * sqrt((x - x_j)^2 + (y - y_j)^2)
    s.a. 0 <= x <= 100,  0 <= y <= 100

Uso:
    python pso_centro_distribucion.py            # usa PSO.xlsx en la misma carpeta
    python pso_centro_distribucion.py datos.xlsx
Requiere: numpy, pandas, openpyxl (y matplotlib opcional para las gráficas)
"""
import sys
import time
import itertools
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# 1. Datos
# ------------------------------------------------------------------
def cargar_datos(ruta="C:\\Users\\ludio\\Downloads\\PSO.xlsx"):
    df = pd.read_excel(ruta)
    C = df[["X", "Y"]].to_numpy(dtype=float)   # coordenadas de clientes
    d = df["Demanda"].to_numpy(dtype=float)    # demandas
    return C, d


# ------------------------------------------------------------------
# 2. Función objetivo (vectorizada: evalúa todo el enjambre a la vez)
# ------------------------------------------------------------------
def costo(P, C, d):
    """P: (n,2) posiciones de las partículas -> (n,) costos."""
    P = np.atleast_2d(P)
    dist = np.linalg.norm(P[:, None, :] - C[None, :, :], axis=2)  # (n, m)
    return dist @ d


# ------------------------------------------------------------------
# 3. PSO
# ------------------------------------------------------------------
def pso(C, d, n_part=30, W=0.7, C1=1.5, C2=1.5,
        lim_inf=0.0, lim_sup=100.0, max_iter=500,
        tol=1e-6, paciencia=50, vmax_frac=0.2, semilla=None):
    """
    Criterio de paro: se detiene al cumplirse lo primero de:
      (a) max_iter iteraciones, o
      (b) 'paciencia' iteraciones consecutivas en que gbest mejora menos que tol.
    """
    rng = np.random.default_rng(semilla)
    dim = 2
    vmax = vmax_frac * (lim_sup - lim_inf)

    X = rng.uniform(lim_inf, lim_sup, (n_part, dim))          # posiciones
    V = rng.uniform(-vmax, vmax, (n_part, dim)) * 0.1          # velocidades pequeñas
    fX = costo(X, C, d)

    pbest, f_pbest = X.copy(), fX.copy()
    g = np.argmin(f_pbest)
    gbest, f_gbest = pbest[g].copy(), f_pbest[g]

    historial = [f_gbest]
    sin_mejora = 0
    it = 0
    motivo = "max_iter"
    for it in range(1, max_iter + 1):
        r1 = rng.random((n_part, dim))
        r2 = rng.random((n_part, dim))
        V = W * V + C1 * r1 * (pbest - X) + C2 * r2 * (gbest - X)
        V = np.clip(V, -vmax, vmax)                     # límite de velocidad
        X = np.clip(X + V, lim_inf, lim_sup)            # restricciones de la región
        fX = costo(X, C, d)

        mejora = fX < f_pbest                           # actualizar pbest
        pbest[mejora], f_pbest[mejora] = X[mejora], fX[mejora]

        g = np.argmin(f_pbest)                          # actualizar gbest
        if f_gbest - f_pbest[g] > tol:
            sin_mejora = 0
        else:
            sin_mejora += 1
        if f_pbest[g] < f_gbest:
            gbest, f_gbest = pbest[g].copy(), f_pbest[g]
        historial.append(f_gbest)

        if sin_mejora >= paciencia:
            motivo = f"estancamiento ({paciencia} it. sin mejora > {tol:g})"
            break

    return gbest, f_gbest, it, motivo, np.array(historial)


# ------------------------------------------------------------------
# 4. Referencia: algoritmo de Weiszfeld (óptimo del problema de Weber)
# ------------------------------------------------------------------
def weiszfeld(C, d, iters=10000, eps=1e-12):
    z = (d @ C) / d.sum()               # centro de gravedad como inicio
    for _ in range(iters):
        r = np.linalg.norm(C - z, axis=1)
        r = np.maximum(r, 1e-12)
        w = d / r
        z_new = (w @ C) / w.sum()
        if np.linalg.norm(z_new - z) < eps:
            break
        z = z_new
    return z, costo(z, C, d)[0]


# ------------------------------------------------------------------
# 5. Iteraciones "a mano" (5 clientes, 3 partículas, 2 iteraciones)
#    Mismos valores que en el reporte, para verificar las cuentas.
# ------------------------------------------------------------------
def iteraciones_a_mano(C, d):
    C5, d5 = C[:5], d[:5]
    W, C1, C2 = 0.7, 1.5, 1.5
    X = np.array([[30., 70.], [60., 40.], [80., 80.]])
    V = np.array([[2., -3.], [3., -4.], [-3., -1.]])
    # números aleatorios fijos (un par r1, r2 por partícula e iteración)
    R = {1: [(0.45, 0.32), (0.81, 0.27), (0.62, 0.74)],
         2: [(0.15, 0.58), (0.93, 0.40), (0.36, 0.69)]}
    f = costo(X, C5, d5)
    pbest, fp = X.copy(), f.copy()
    g = np.argmin(fp); gbest, fg = pbest[g].copy(), fp[g]
    print("\n=== Iteraciones a mano (5 clientes) ===")
    print("t=0  X=", X.tolist(), " f=", np.round(f, 4), " gbest=", gbest, round(fg, 4))
    for t in (1, 2):
        for i in range(3):
            r1, r2 = R[t][i]
            V[i] = W * V[i] + C1 * r1 * (pbest[i] - X[i]) + C2 * r2 * (gbest - X[i])
            X[i] = np.clip(X[i] + V[i], 0, 100)
        f = costo(X, C5, d5)
        mej = f < fp
        pbest[mej], fp[mej] = X[mej], f[mej]
        g = np.argmin(fp); gbest, fg = pbest[g].copy(), fp[g]
        print(f"t={t}  V=", np.round(V, 4).tolist())
        print(f"     X=", np.round(X, 4).tolist(), " f=", np.round(f, 4))
        print(f"     gbest=", np.round(gbest, 4), round(fg, 4))


# ------------------------------------------------------------------
# 6. Experimento: toda la combinatoria de parámetros (2^3 = 8 combinaciones)
# ------------------------------------------------------------------
def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else "C:\\Users\\ludio\\Downloads\\PSO.xlsx"
    C, d = cargar_datos(ruta)
    iteraciones_a_mano(C, d)

    z_opt, f_opt = weiszfeld(C, d)
    print(f"\nReferencia Weiszfeld: x*={z_opt.round(4)}, f*={f_opt:.4f}")

    N_PART = 30
    Ws, C1s, C2s = [0.4, 0.9], [1.5, 2.0], [1.5, 2.0]
    CORRIDAS = 30           # corridas independientes por combinación
    filas = []
    for k, (W, C1, C2) in enumerate(itertools.product(Ws, C1s, C2s), start=1):
        fs, its, ts, xs = [], [], [], []
        for s in range(CORRIDAS):
            t0 = time.perf_counter()
            xb, fb, it, motivo, _ = pso(C, d, N_PART, W, C1, C2, semilla=1000 * k + s)
            ts.append(time.perf_counter() - t0)
            fs.append(fb); its.append(it); xs.append(xb)
        b = int(np.argmin(fs))
        filas.append(dict(comb=k, W=W, C1=C1, C2=C2,
                          x=xs[b][0], y=xs[b][1], f_mejor=min(fs),
                          f_prom=np.mean(fs), f_desv=np.std(fs),
                          f_peor=max(fs), it_prom=np.mean(its),
                          t_prom_ms=1000 * np.mean(ts)))
    tabla = pd.DataFrame(filas)
    pd.set_option("display.width", 200)
    print(tabla.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    tabla.to_csv("resultados_pso.csv", index=False)

    # Gráficas (opcional)
    try:
        import matplotlib.pyplot as plt
        mejor = tabla.loc[tabla.f_prom.idxmin()]
        xb, fb, it, motivo, hist = pso(C, d, N_PART, mejor.W, mejor.C1, mejor.C2,
                                       semilla=1000 * int(mejor.comb))
        print(f"\nMejor combinación #{int(mejor.comb)}: paro por {motivo} en it={it}")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].plot(hist); ax[0].set_xlabel("Iteración"); ax[0].set_ylabel("f(gbest)")
        ax[0].set_title("Convergencia PSO"); ax[0].grid(alpha=.3)
        ax[1].scatter(C[:, 0], C[:, 1], s=d * 2, alpha=.5, label="Clientes (tamaño = demanda)")
        ax[1].scatter(*xb, c="red", marker="*", s=250, label="Centro óptimo")
        ax[1].set_xlim(0, 100); ax[1].set_ylim(0, 100); ax[1].legend(loc="lower left")
        ax[1].set_title("Ubicación del centro de distribución")
        plt.tight_layout(); plt.savefig("pso_resultados.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
