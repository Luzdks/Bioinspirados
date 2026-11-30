"""
Algoritmo Genético para el problema de Bisección de Grafos.

Problema: dividir los N (par) nodos de G = (V, E) en dos conjuntos A y B de
igual tamaño (N/2) minimizando el número de aristas que cruzan entre ellos.

Representación: cromosoma binario de longitud N.
    x[i] = 0  -> el nodo i+1 pertenece a la partición A
    x[i] = 1  -> el nodo i+1 pertenece a la partición B
"""
import random
import sys

# ----------------------------------------------------------------------------
# Datos del problema
# ----------------------------------------------------------------------------
N = 16
E = [(1, 2), (1, 9), (1, 14), (2, 3), (2, 5), (3, 4), (3, 5), (3, 6), (3, 7),
     (4, 6), (5, 7), (5, 9), (5, 10), (6, 7), (6, 8), (7, 8), (7, 11), (8, 11),
     (9, 10), (9, 13), (9, 14), (10, 11), (10, 12), (12, 16), (13, 15),
     (13, 16), (14, 15), (15, 16)]

# ----------------------------------------------------------------------------
# Parámetros del AG
# ----------------------------------------------------------------------------
TAM_POBLACION = 30      # tamaño de la población
PC = 0.8                # probabilidad de cruce
PM = 0.2                # probabilidad de mutación (por individuo, mutación por intercambio)
MAX_GEN = 100           # criterio de paro 1: número máximo de generaciones
MAX_SIN_MEJORA = 25     # criterio de paro 2: generaciones sin mejorar al mejor
K_TORNEO = 2            # tamaño del torneo


# ----------------------------------------------------------------------------
# Operadores
# ----------------------------------------------------------------------------
def fitness(x):
    """Número de aristas de corte (a minimizar)."""
    return sum(1 for (u, v) in E if x[u - 1] != x[v - 1])


def es_factible(x):
    """Un cromosoma es factible si tiene exactamente N/2 unos."""
    return sum(x) == N // 2


def inicializar(rng):
    """Individuo aleatorio y factible: permutación de N/2 ceros y N/2 unos."""
    x = [0] * (N // 2) + [1] * (N // 2)
    rng.shuffle(x)
    return x


def reparar(x, rng):
    """Si sobran unos (o ceros) se cambian al valor contrario, eligiendo las
    posiciones al azar, hasta que el cromosoma quede balanceado."""
    x = x[:]
    exceso = sum(x) - N // 2
    if exceso > 0:      # sobran unos  -> algunos 1 pasan a 0
        pos = [i for i in range(N) if x[i] == 1]
        for i in rng.sample(pos, exceso):
            x[i] = 0
    elif exceso < 0:    # faltan unos  -> algunos 0 pasan a 1
        pos = [i for i in range(N) if x[i] == 0]
        for i in rng.sample(pos, -exceso):
            x[i] = 1
    return x


def torneo(pob, fit, rng):
    """Selección por torneo binario: gana el de menor corte."""
    cand = rng.sample(range(len(pob)), K_TORNEO)
    return pob[min(cand, key=lambda i: fit[i])]


def cruce_un_punto(p1, p2, rng):
    """Cruce de un punto; el punto k se elige uniforme en {1,...,N-1}."""
    k = rng.randint(1, N - 1)
    return p1[:k] + p2[k:], p2[:k] + p1[k:]


def mutar(x, rng):
    """Mutación por intercambio: un 0 y un 1 cambian de valor (mantiene factibilidad)."""
    x = x[:]
    i = rng.choice([j for j in range(N) if x[j] == 0])
    k = rng.choice([j for j in range(N) if x[j] == 1])
    x[i], x[k] = 1, 0
    return x


# ----------------------------------------------------------------------------
# Algoritmo genético
# ----------------------------------------------------------------------------
def ag(semilla=None, verbose=True):
    rng = random.Random(semilla)
    pob = [inicializar(rng) for _ in range(TAM_POBLACION)]
    fit = [fitness(x) for x in pob]
    i_best = min(range(TAM_POBLACION), key=lambda i: fit[i])
    mejor, f_mejor = pob[i_best][:], fit[i_best]
    historial = [(0, f_mejor, sum(fit) / len(fit))]
    sin_mejora = 0
    gen = 0

    while gen < MAX_GEN and sin_mejora < MAX_SIN_MEJORA:
        gen += 1
        hijos = []
        while len(hijos) < TAM_POBLACION:
            p1, p2 = torneo(pob, fit, rng), torneo(pob, fit, rng)
            if rng.random() < PC:
                h1, h2 = cruce_un_punto(p1, p2, rng)
            else:
                h1, h2 = p1[:], p2[:]
            for h in (h1, h2):
                if not es_factible(h):
                    h = reparar(h, rng)
                if rng.random() < PM:
                    h = mutar(h, rng)
                hijos.append(h)
        hijos = hijos[:TAM_POBLACION]
        f_hijos = [fitness(h) for h in hijos]

        # Reemplazo (mu + lambda): padres + hijos, se quedan los mejores
        # TAM_POBLACION sin individuos repetidos (si alcanzan).
        todos = sorted(zip(pob + hijos, fit + f_hijos), key=lambda t: t[1])
        vistos, nueva = set(), []
        for x, f in todos:
            if tuple(x) not in vistos:
                vistos.add(tuple(x)); nueva.append((x, f))
            if len(nueva) == TAM_POBLACION:
                break
        for x, f in todos:                      # relleno si faltaran
            if len(nueva) == TAM_POBLACION:
                break
            nueva.append((x, f))
        pob = [x for x, _ in nueva]
        fit = [f for _, f in nueva]

        if fit[0] < f_mejor:
            mejor, f_mejor, sin_mejora = pob[0][:], fit[0], 0
        else:
            sin_mejora += 1
        historial.append((gen, f_mejor, sum(fit) / len(fit)))
        if verbose:
            print(f"Gen {gen:3d} | mejor corte = {f_mejor} | promedio = {sum(fit)/len(fit):.2f}")

    return mejor, f_mejor, gen, historial


def mostrar(x):
    A = [i + 1 for i in range(N) if x[i] == 0]
    B = [i + 1 for i in range(N) if x[i] == 1]
    cortes = [(u, v) for (u, v) in E if x[u - 1] != x[v - 1]]
    print("Cromosoma :", "".join(map(str, x)))
    print("Partición A:", A)
    print("Partición B:", B)
    print("Aristas de corte:", cortes, "->", len(cortes))


if __name__ == "__main__":
    semilla = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    mejor, f_mejor, gens, _ = ag(semilla)
    print(f"\nTerminó en la generación {gens}")
    mostrar(mejor)
