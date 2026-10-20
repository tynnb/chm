import math

def readMatrix(file):
    with open(file, 'r') as f:
        lines = f.readlines()
    n = int(lines[0].strip())
    A = []
    for i in range(1, n + 1):
        row = list(map(float, lines[i].strip().split()))
        A.append(row)
    return A, n

def findMaxDiagonal(A, n):
    maxVal = 0.0
    maxI = 0
    maxJ = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i][j]) > maxVal:
                maxVal = abs(A[i][j])
                maxI = i
                maxJ = j
    return maxI, maxJ, maxVal

def computeRotation(aii, ajj, aij):
    if abs(aij) < 1e-15:
        return 1.0, 0.0
    if abs(aii - ajj) < 1e-15:
        c = math.sqrt(2) / 2
        s = c
        return c, s
    phi = 0.5 * math.atan(2 * aij / (aii - ajj))
    c = math.cos(phi)
    s = math.sin(phi)
    return c, s

def jacobi(A, n, eps=0.01, maxIter=10000):
    A = [row[:] for row in A]
    V = [[0.0] * n for _ in range(n)]
    for i in range(n):
        V[i][i] = 1.0
    for k in range(maxIter):
        i, j, maxVal = findMaxDiagonal(A, n)
        if maxVal < eps:
            break
        c, s = computeRotation(A[i][i], A[j][j], A[i][j])
        row_i = A[i][:]
        row_j = A[j][:]
        for m in range(n):
            A[i][m] = c * row_i[m] + s * row_j[m]
            A[j][m] = -s * row_i[m] + c * row_j[m]
        col_i = [A[m][i] for m in range(n)]
        col_j = [A[m][j] for m in range(n)]
        for m in range(n):
            A[m][i] = c * col_i[m] + s * col_j[m]
            A[m][j] = -s * col_i[m] + c * col_j[m]
        A[i][j] = 0.0
        A[j][i] = 0.0
        col_i = [V[m][i] for m in range(n)]
        col_j = [V[m][j] for m in range(n)]
        for m in range(n):
            V[m][i] = c * col_i[m] + s * col_j[m]
            V[m][j] = -s * col_i[m] + c * col_j[m]
    eigenvalues = [A[i][i] for i in range(n)]
    return eigenvalues, V

def multiplyMatrix(A, B, n):
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]
    return C

def buildLambda(eigenvalues, n):
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        L[i][i] = eigenvalues[i]
    return L

def printMatrix(M, name):
    print()
    print(name + ":")
    for row in M:
        line = "  ".join("{:+9.5f}".format(v) for v in row)
        print("  " + line)

def main():
    A, n = readMatrix('input4.txt')
    eps = 0.01
    print("Заданная точность: {0}".format(eps))
    eigenvalues, V = jacobi(A, n, eps)
    print()
    print("Собственные значения:")
    for i in range(n):
        print("  lambda[{0}] = {1:+.6f}".format(i + 1, eigenvalues[i]))
    printMatrix(V, "Матрица собственных векторов V (по столбцам)")
    Lambda = buildLambda(eigenvalues, n)
    AV = multiplyMatrix(A, V, n)
    VL = multiplyMatrix(V, Lambda, n)
    print()
    print("Проверка A * V = V * Lambda:")
    maxErr = 0.0
    for i in range(n):
        for j in range(n):
            err = abs(AV[i][j] - VL[i][j])
            if err > maxErr:
                maxErr = err
    print("Максимальная погрешность: {0:.6e}".format(maxErr))
    if maxErr < 1e-2:
        print("Результат: равенство выполняется")
    else:
        print("Результат: равенство не выполняется")

if __name__ == "__main__":
    main()