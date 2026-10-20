def readMatrix(file):
    with open(file, 'r') as f:
        lines = f.readlines()
        n = int(lines[0])
        A = []
        B = []
        for i in range(1, n + 1):
            row = list(map(int, lines[i].split()))
            A.append(row[:-1])
            B.append(row[-1])
    return A, B, n

def LUDecomposition(A, n):
    P = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    swaps = 0
    U = [row[:] for row in A]
    L = [[0 for i in range(n)] for i in range(n)]
    for i in range(n):
        maxElem = 0
        k = 0
        for j in range(i, n):
            if abs(U[j][i]) > maxElem:
                maxElem = abs(U[j][i])
                k = j
        if i != k:
            U[i], U[k] = U[k], U[i]
            P[i], P[k] = P[k], P[i]
            L[i][:i], L[k][:i] = L[k][:i], L[i][:i]
            swaps += 1
        L[i][i] = 1
        for j in range(i + 1, n):
            factor = U[j][i] / U[i][i]
            L[j][i] = factor
            for m in range(i, n):
                U[j][m] = U[j][m] - factor * U[i][m]
    return L, U, P, swaps

def multiplyMatrix(A, B, n):
    C = [[0 for i in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]
    return C

def solveSystem(L, U, P, B, n):
    Pb = [sum(P[i][j] * B[j] for j in range(n)) for i in range(n)]
    z = [0] * n
    for i in range(n):
        s = Pb[i]
        for j in range(i):
            s -= L[i][j] * z[j]
        z[i] = s / L[i][i]
    x = [0] * n
    for i in range(n - 1, -1, -1):
        s = z[i]
        for j in range(i + 1, n):
            s -= U[i][j] * x[j]
        x[i] = s / U[i][i]
    return x

def det(U, swaps):
    det = 1
    for i in range(len(U)):
        det *= U[i][i]
    det *= (-1) ** swaps
    return det

def inverse(L, U, P, n):
    inv = [[0] * n for i in range(n)]
    for i in range(n):
        e = [1 if j == i else 0 for j in range(n)]
        x = solveSystem(L, U, P, e, n)
        for j in range(n):
            inv[j][i] = x[j]
    return inv

if __name__ == "__main__":
    A, B, n = readMatrix("input1.txt")
    L, U, P, swaps = LUDecomposition(A, n)
    print("Матрица L:")
    for row in L:
        print(["%8.4f" % v for v in row])
    print("\nМатрица U:")
    for row in U:
        print(["%8.4f" % v for v in row])
    LU = multiplyMatrix(L, U, n)
    print("\nL * U:")
    for row in LU:
        print(["%8.4f" % v for v in row])
    x = solveSystem(L, U, P, B, n)
    print("\nРешение СЛАУ:")
    for i, xi in enumerate(x):
        print(f"x{i+1} = {xi:.6f}")
    inv = inverse(L, U, P, n)
    print("\nОбратная матрица:")
    for row in inv:
        print(["%8.4f" % v for v in row])
    d = det(U, swaps)
    print(f"\nОпределитель: {d:.6f}")
    E = multiplyMatrix(A, inv, n)
    print("\nПроверка A * A^-1:")
    for row in E:
        print(["%8.4f" % v for v in row])
    PA = multiplyMatrix(P, A, n)
    print("\nПроверка P * A:")
    for row in PA:
        print(["%8.4f" % v for v in row])