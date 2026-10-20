def readMatrix(file):
    with open(file, 'r') as f:
        lines = f.readlines()
    n = int(lines[0].strip())
    a = list(map(float, lines[1].split()))
    b = list(map(float, lines[2].split()))
    c = list(map(float, lines[3].split()))
    d = list(map(float, lines[4].split()))
    return a, b, c, d, n

def forwardSweep(a, b, c, d, n):
    P = [0.0] * (n + 1)
    Q = [0.0] * (n + 1)
    P[1] = -c[0] / b[0]
    Q[1] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] + a[i] * P[i]
        if abs(denom) < 1e-15:
            print("Деление на ноль в прямом ходе")
            return None, None
        P[i + 1] = -c[i] / denom
        Q[i + 1] = (d[i] - a[i] * Q[i]) / denom
    P[n] = 0.0
    return P, Q

def backwardSweep(P, Q, n):
    x = [0.0] * n
    x[n - 1] = Q[n]
    for i in range(n - 2, -1, -1):
        x[i] = P[i + 1] * x[i + 1] + Q[i + 1]
    return x

def main():
    a, b, c, d, n = readMatrix('input2.txt')
    P, Q = forwardSweep(a, b, c, d, n)
    if P is None:
        return
    print("Прогоночные коэффициенты P:")
    for i in range(1, n + 1):
        print("  P[{0}] = {1:.6f}".format(i, P[i]))
    print()
    print("Прогоночные коэффициенты Q:")
    for i in range(1, n + 1):
        print("  Q[{0}] = {1:.6f}".format(i, Q[i]))
    x = backwardSweep(P, Q, n)
    print()
    print("Решение системы:")
    for i in range(n):
        print("  x{0} = {1:.6f}".format(i + 1, x[i]))

if __name__ == "__main__":
    main()