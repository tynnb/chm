def readMatrix(file):
    with open(file, 'r') as f:
        lines = f.readlines()
    n = int(lines[0].strip())
    A = []
    B = []
    for i in range(1, n + 1):
        row = list(map(float, lines[i].strip().split()))
        A.append(row[:-1])
        B.append(row[-1])
    return A, B, n

def buildAlphaBeta(A, b, n):
    alpha = [[0.0] * n for k in range(n)]
    beta = [0.0] * n
    for i in range(n):
        beta[i] = b[i] / A[i][i]
        for j in range(n):
            if i == j:
                continue
            alpha[i][j] = -A[i][j] / A[i][i]
    return alpha, beta

def simpleIteration(alpha, beta, eps=0.01, maxIter=10000):
    n = len(beta)
    x = [0.0] * n
    for k in range(maxIter):
        xNew = [0.0] * n
        for i in range(n):
            s = beta[i]
            for j in range(n):
                s += alpha[i][j] * x[j]
            xNew[i] = s
        diff = 0.0
        for i in range(n):
            if abs(xNew[i] - x[i]) > diff:
                diff = abs(xNew[i] - x[i])
        x = xNew
        if diff < eps:
            return x, k + 1
    print("Не сошлось за", maxIter, "итераций")
    return x, maxIter

def zeidel(alpha, beta, eps=0.01, maxIter=10000):
    n = len(beta)
    x = [0.0] * n
    for k in range(maxIter):
        xOld = x[:]
        for i in range(n):
            s = beta[i]
            for j in range(n):
                s += alpha[i][j] * x[j]
            x[i] = s
        diff = 0.0
        for i in range(n):
            if abs(x[i] - xOld[i]) > diff:
                diff = abs(x[i] - xOld[i])
        if diff < eps:
            return x, k + 1
    print("Не сошлось за", maxIter, "итераций")
    return x, maxIter

def main():
    A, b, n = readMatrix('input3.txt')
    alpha, beta = buildAlphaBeta(A, b, n)
    eps = 0.01
    print("Заданная точность: {0}".format(eps))
    x1, it1 = simpleIteration(alpha, beta, eps)
    x2, it2 = zeidel(alpha, beta, eps)
    print()
    print("Количество итераций:")
    print("  Метод простых итераций: {0}".format(it1))
    print("  Метод Зейделя: {0}".format(it2))
    x_exact, _ = zeidel(alpha, beta, eps=1e-8, maxIter=100000)
    print()
    print("Эталонное решение (метод Зейделя при eps = 1e-8):")
    for i in range(n):
        print("  x{0} = {1:.8f}".format(i + 1, x_exact[i]))
    print()
    print("Сравнение методов по скорости сходимости:")
    if it2 < it1:
        print("Метод Зейделя сходится быстрее в {0:.2f} раза".format(it1 / it2))
    elif it1 < it2:
        print("Метод простых итераций сходится быстрее в {0:.2f} раза".format(it2 / it1))
    else:
        print("Методы сходятся за одинаковое число итераций")

if __name__ == "__main__":
    main()