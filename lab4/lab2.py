from sympy import symbols, sympify, lambdify, solve, expand, E
import re
import math

def read_input(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        lines = [line.strip() for line in file if line.strip()]
    h = float(lines[4]) if len(lines) > 4 else 0.1
    return lines[0], lines[1], lines[2], lines[3], h

def parse(s):
    return sympify(s.replace('^', '**'), locals={'e': E})

def prepare_boundary(condition):
    y, z = symbols('y z')
    point = float(parse(re.findall(r"y'?\(([^)]+)\)", condition)[0]))
    condition = re.sub(r"y'\([^)]+\)", "z", condition)
    condition = re.sub(r"y\([^)]+\)", "y", condition)
    left, right = condition.split('=')
    expr = expand(parse(left) - parse(right))
    return point, float(expr.coeff(y)), float(expr.coeff(z)), -float(expr.subs({y: 0, z: 0}))

def prepare_functions(eq_str, exact_str):
    x, y, z, w = symbols('x y z w')
    eq_str = eq_str.replace("y''", "w").replace("y'", "z")
    left, right = eq_str.split('=')
    solutions = solve(parse(left) - parse(right), w)
    if len(solutions) != 1:
        raise ValueError("Не удалось выразить y''")
    g_expr = expand(solutions[0])
    f = lambdify((x, y, z), z, modules=['math'])
    g = lambdify((x, y, z), g_expr, modules=['math'])
    p = lambdify(x, -g_expr.coeff(z), modules=['math'])
    q = lambdify(x, -g_expr.coeff(y), modules=['math'])
    r = lambdify(x, g_expr.subs({y: 0, z: 0}), modules=['math'])
    exact = lambdify(x, parse(exact_str), modules=['math'])
    return f, g, p, q, r, exact

def create_grid(a, b, h):
    n = round((b - a) / h)
    if h <= 0 or n < 3 or not math.isclose(n * h, b - a):
        raise ValueError("Некорректный шаг сетки")
    return [a + k * h for k in range(n + 1)]

def runge_kutta_step(f, g, x, y, z, h):
    K1 = h * f(x, y, z)
    L1 = h * g(x, y, z)
    K2 = h * f(x + h / 2, y + K1 / 2, z + L1 / 2)
    L2 = h * g(x + h / 2, y + K1 / 2, z + L1 / 2)
    K3 = h * f(x + h / 2, y + K2 / 2, z + L2 / 2)
    L3 = h * g(x + h / 2, y + K2 / 2, z + L2 / 2)
    K4 = h * f(x + h, y + K3, z + L3)
    L4 = h * g(x + h, y + K3, z + L3)
    return (y + (K1 + 2 * K2 + 2 * K3 + K4) / 6, z + (L1 + 2 * L2 + 2 * L3 + L4) / 6)

def runge_kutta_method(f, g, a, b, y0, z0, h):
    X = create_grid(a, b, h)
    Y, Z = [y0], [z0]
    for k in range(len(X) - 1):
        y, z = runge_kutta_step(f, g, X[k], Y[k], Z[k], h)
        Y.append(y)
        Z.append(z)
    return X, Y, Z

def initial_conditions(eta, alpha, beta, value):
    if beta != 0:
        return eta, (value - alpha * eta) / beta
    if alpha != 0:
        return value / alpha, eta
    raise ValueError("Некорректное граничное условие")

def shooting_method(f, g, left, right, h, eps=1e-10, max_iter=100):
    a, alpha, beta, ya = left
    b, delta, gamma, yb = right

    def calculate(eta):
        y0, z0 = initial_conditions(eta, alpha, beta, ya)
        X, Y, Z = runge_kutta_method(f, g, a, b, y0, z0, h)
        return X, Y, delta * Y[-1] + gamma * Z[-1] - yb

    eta0, eta1 = 1.0, 0.8
    X0, Y0, phi0 = calculate(eta0)
    X1, Y1, phi1 = calculate(eta1)
    if abs(phi0) <= eps:
        return X0, Y0
    if abs(phi1) <= eps:
        return X1, Y1
    for _ in range(max_iter):
        if abs(phi1 - phi0) < 1e-15:
            raise ValueError("Нулевой знаменатель метода секущих")
        eta2 = eta1 - (eta1 - eta0) * phi1 / (phi1 - phi0)
        X, Y, phi2 = calculate(eta2)
        if abs(phi2) <= eps:
            return X, Y
        eta0, eta1 = eta1, eta2
        phi0, phi1 = phi1, phi2
    raise ValueError("Метод стрельбы не сошелся")


def tridiagonal_method(A, B, C, D):
    n = len(B)
    P, Q = [0.0] * n, [0.0] * n
    P[0] = -C[0] / B[0]
    Q[0] = D[0] / B[0]
    for k in range(1, n):
        den = B[k] + A[k] * P[k - 1]
        if abs(den) < 1e-15:
            raise ValueError("Нулевой знаменатель прогонки")
        P[k] = -C[k] / den
        Q[k] = (D[k] - A[k] * Q[k - 1]) / den
    Y = [0.0] * n
    Y[-1] = Q[-1]
    for k in range(n - 2, -1, -1):
        Y[k] = P[k] * Y[k + 1] + Q[k]
    return Y


def finite_difference_method(p, q, r, left, right, h):
    a, alpha, beta, ya = left
    b, delta, gamma, yb = right
    X = create_grid(a, b, h)
    N = len(X) - 1
    s = 1 if beta == 0 else 0
    e = N - 1 if gamma == 0 else N
    m = e - s + 1
    A, B, C, D = [0.0] * m, [0.0] * m, [0.0] * m, [0.0] * m
    for k in range(s, e + 1):
        i = k - s
        if k == 0:
            B[i], C[i], D[i] = alpha - beta / h, beta / h, ya
        elif k == N:
            A[i], B[i], D[i] = -gamma / h, delta + gamma / h, yb
        else:
            A[i] = 1 - p(X[k]) * h / 2
            B[i] = -2 + h ** 2 * q(X[k])
            C[i] = 1 + p(X[k]) * h / 2
            D[i] = h ** 2 * r(X[k])
            if k == 1 and s == 1:
                D[i] -= A[i] * ya / alpha
                A[i] = 0.0
            if k == N - 1 and e == N - 1:
                D[i] -= C[i] * yb / delta
                C[i] = 0.0
    Y = [0.0] * (N + 1)
    Y[s:e + 1] = tridiagonal_method(A, B, C, D)
    if s == 1:
        Y[0] = ya / alpha
    if e == N - 1:
        Y[N] = yb / delta
    return X, Y

def runge_romberg(Y, Y2, p):
    return [abs(Y[k] - Y2[k // 2]) / (2 ** p - 1) if k % 2 == 0 else None
            for k in range(len(Y))]

def print_table(X, Y, exact, R):
    print(f"{'k':>3} | {'x_k':>6} | {'y_k':>14} | {'y_ист':>14} | "
          f"{'Погрешность':>12} | {'Рунге-Ромберг':>13}")
    errors = [abs(exact(X[k]) - Y[k]) for k in range(len(X))]
    for k in range(len(X)):
        rr = f"{R[k]:13.3e}" if R[k] is not None else f"{'-':>13}"
        print(f"{k:3d} | {X[k]:6.3f} | {Y[k]:14.9f} | {exact(X[k]):14.9f} | "
              f"{errors[k]:12.3e} | {rr}")
    print(f"Максимальная погрешность: {max(errors):.3e}")
    print(f"Максимальная оценка Рунге-Ромберга: {max(r for r in R if r is not None):.3e}")

def main():
    eq_str, left_str, right_str, exact_str, h = read_input('input2.txt')
    left = prepare_boundary(left_str)
    right = prepare_boundary(right_str)
    f, g, p, q, r, exact = prepare_functions(eq_str, exact_str)
    if round((right[0] - left[0]) / h) % 2:
        raise ValueError("Для оценки Рунге-Ромберга число интервалов должно быть чётным")
    print(f"Метод стрельбы, шаг h = {h}")
    X, Y = shooting_method(f, g, left, right, h)
    _, Y2 = shooting_method(f, g, left, right, 2 * h)
    print_table(X, Y, exact, runge_romberg(Y, Y2, 4))
    print(f"\nКонечно-разностный метод, шаг h = {h}")
    X, Y = finite_difference_method(p, q, r, left, right, h)
    _, Y2 = finite_difference_method(p, q, r, left, right, 2 * h)
    order = 2 if left[2] == 0 and right[2] == 0 else 1
    print_table(X, Y, exact, runge_romberg(Y, Y2, order))

if __name__ == "__main__":
    main()