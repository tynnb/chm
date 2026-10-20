import math
import sys
import numpy as np

EPS_DEFAULT = 1e-6
MAX_ITER_DEFAULT = 2000

def readMatrix(file):
    with open(file, 'r') as f:
        lines = f.readlines()
    n = int(lines[0].strip())
    A = []
    for i in range(1, n + 1):
        row = list(map(float, lines[i].strip().split()))
        A.append(row)
    return A, n

def identity(n):
    E = [[0.0] * n for _ in range(n)]
    for i in range(n):
        E[i][i] = 1.0
    return E

def multiplyMatrix(A, B, n):
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C

def copyMatrix(A, n):
    return [row[:] for row in A]

def householderVector(b):
    m = len(b)
    normB = math.sqrt(sum(x * x for x in b))
    if normB < 1e-15:
        return [0.0] * m
    signB1 = 1.0 if b[0] >= 0 else -1.0
    v = b[:]
    v[0] += signB1 * normB
    return v

def householderMatrix(v):
    m = len(v)
    vtv = sum(x * x for x in v)
    if vtv < 1e-15:
        return identity(m)
    H = identity(m)
    for i in range(m):
        for j in range(m):
            H[i][j] -= 2.0 * v[i] * v[j] / vtv
    return H

def embedHouseholder(Hp, k, n):
    H = identity(n)
    m = n - k
    for p in range(m):
        for q in range(m):
            H[k + p][k + q] = Hp[p][q]
    return H

def qrDecomposition(A, n):
    R = copyMatrix(A, n)
    Q = identity(n)
    for k in range(n - 1):
        b = [R[i][k] for i in range(k, n)]
        v = householderVector(b)
        Hp = householderMatrix(v)
        H = embedHouseholder(Hp, k, n)
        R = multiplyMatrix(H, R, n)
        Q = multiplyMatrix(Q, H, n)
    return Q, R

def qrAlgorithm(A, n, eps=EPS_DEFAULT, maxIter=MAX_ITER_DEFAULT):
    Ak = copyMatrix(A, n)
    for _ in range(maxIter):
        below = 0.0
        for i in range(1, n):
            for j in range(i):
                below += Ak[i][j] * Ak[i][j]
        if math.sqrt(below) < eps:
            return Ak
        Q, R = qrDecomposition(Ak, n)
        Ak = multiplyMatrix(R, Q, n)
    return Ak

def extractEigenvalues(Ak, n, eps=1e-8):
    vals = []
    i = 0
    while i < n:
        if i < n - 1 and abs(Ak[i + 1][i]) > eps:
            a = Ak[i][i]
            b = Ak[i][i + 1]
            c = Ak[i + 1][i]
            d = Ak[i + 1][i + 1]
            tr = a + d
            det = a * d - b * c
            disc = tr * tr - 4.0 * det
            if disc < 0:
                re = tr / 2.0
                im = math.sqrt(-disc) / 2.0
                vals.append(complex(re, im))
                vals.append(complex(re, -im))
            else:
                r = math.sqrt(disc)
                vals.append((tr + r) / 2.0)
                vals.append((tr - r) / 2.0)
            i += 2
        else:
            vals.append(Ak[i][i])
            i += 1
    return vals

def printMatrix(M, name):
    print()
    print(name + ":")
    for row in M:
        line = "  ".join("{:+10.6f}".format(v) for v in row)
        print("  " + line)

def printEigenvalues(values, title):
    print()
    print(title)
    for i, lam in enumerate(values):
        if isinstance(lam, complex) and abs(lam.imag) > 1e-12:
            print("  lambda[{0}] = {1:+.6f} {2:+.6f}i".format(
                i + 1, lam.real, lam.imag))
        else:
            re = lam.real if isinstance(lam, complex) else lam
            print("  lambda[{0}] = {1:+.6f}".format(i + 1, re))

def solveMainTask(input_file='input5.txt', eps=EPS_DEFAULT):
    A, n = readMatrix(input_file)
    print("Точность eps = {0}".format(eps))
    printMatrix(A, "Исходная матрица A")
    Q, R = qrDecomposition(A, n)
    printMatrix(Q, "Матрица Q")
    printMatrix(R, "Матрица R")
    QR = multiplyMatrix(Q, R, n)
    printMatrix(QR, "Результат умножения Q и R")
    err = 0.0
    for i in range(n):
        for j in range(n):
            err = max(err, abs(QR[i][j] - A[i][j]))
    print("\nМаксимальное отклонение ||QR - A||_max = {0:.3e}".format(err))
    Ak = qrAlgorithm(A, n, eps)
    printMatrix(Ak, "Матрица после QR-алгоритма")
    eigenvalues = extractEigenvalues(Ak, n, eps)
    printEigenvalues(eigenvalues, "Найденные собственные значения:")

def solveComplexExample(file='complex_input.txt'):
    print()
    print("Пример матрицы с комплексно-сопряжёнными собственными значениями")
    A, n = readMatrix(file)
    eps = 1e-10
    printMatrix(A, "Матрица A")
    print("Ожидаемый спектр: 2 ± i, 3")
    Ak = qrAlgorithm(A, n, eps, maxIter=5000)
    printMatrix(Ak, "Матрица после QR-алгоритма (виден 2x2-блок)")
    mine = extractEigenvalues(Ak, n, eps=1e-8)
    printEigenvalues(mine, "Собственные значения (найдены нашим алгоритмом):")
    ref = np.linalg.eigvals(np.array(A))
    print("\nПроверка (NumPy):")
    for i, lam in enumerate(ref):
        print("  lambda[{0}] = {1}".format(i + 1, lam))
    print("\nКомплексно-сопряжённая пара:")
    for lam in mine:
        if isinstance(lam, complex) and abs(lam.imag) > 1e-8:
            print("  {0:+.6f}{1:+.6f}i  и  {2:+.6f}{3:+.6f}i".format(
                lam.real, lam.imag, lam.real, -lam.imag))
            break

def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else 'input5.txt'
    solveMainTask(input_file, EPS_DEFAULT)
    solveComplexExample('complex_input.txt')

if __name__ == "__main__":
    main()