from sympy import symbols, sympify, lambdify, solve, E
import math

def read_input(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        lines = [line.strip() for line in file if line.strip()]
    eq_str = lines[0]
    y0 = float(sympify(lines[1].replace('^', '**'), locals={'e': E}))
    z0 = float(sympify(lines[2].replace('^', '**'), locals={'e': E}))
    a, b = map(float, lines[3].split())
    h = float(lines[4])
    exact_str = lines[5]
    return eq_str, y0, z0, a, b, h, exact_str

def prepare_functions(eq_str, exact_str):
    x, y, z, w = symbols('x y z w')
    eq_str = eq_str.replace("y''", "w").replace("y'", "z").replace('^', '**')
    left, right = eq_str.split('=')
    solutions = solve(sympify(left) - sympify(right), w)
    if len(solutions) != 1:
        raise ValueError("Не удалось выразить y''")
    f = lambdify((x, y, z), z, modules=['math'])
    g = lambdify((x, y, z), solutions[0], modules=['math'])
    exact = lambdify(x, sympify(exact_str.replace('^', '**'), locals={'e': E}), modules=['math'])
    return f, g, exact

def create_grid(a, b, h):
    n = round((b - a) / h)
    if h <= 0 or n < 1 or not math.isclose(n * h, b - a, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Шаг должен делить длину отрезка без остатка")
    return [a + k * h for k in range(n + 1)]

def euler_method(f, g, a, b, y0, z0, h):
    X = create_grid(a, b, h)
    Y, Z = [y0], [z0]
    for k in range(len(X) - 1):
        Y.append(Y[k] + h * f(X[k], Y[k], Z[k]))
        Z.append(Z[k] + h * g(X[k], Y[k], Z[k]))
    return X, Y, Z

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

def adams_method(f, g, a, b, y0, z0, h):
    X = create_grid(a, b, h)
    if len(X) < 5:
        raise ValueError("Для метода Адамса нужно не менее 4 интервалов")
    Y, Z = [y0], [z0]
    for k in range(3):
        y, z = runge_kutta_step(f, g, X[k], Y[k], Z[k], h)
        Y.append(y)
        Z.append(z)
    F = [f(X[k], Y[k], Z[k]) for k in range(4)]
    G = [g(X[k], Y[k], Z[k]) for k in range(4)]
    for k in range(3, len(X) - 1):
        y = Y[k] + h / 24 * (55 * F[k] - 59 * F[k - 1] + 37 * F[k - 2] - 9 * F[k - 3])
        z = Z[k] + h / 24 * (55 * G[k] - 59 * G[k - 1] + 37 * G[k - 2] - 9 * G[k - 3])
        Y.append(y)
        Z.append(z)
        F.append(f(X[k + 1], y, z))
        G.append(g(X[k + 1], y, z))
    return X, Y, Z

def runge_romberg(Y, Y2, p):
    return [abs(Y[k] - Y2[k // 2]) / (2 ** p - 1) if k % 2 == 0 else None for k in range(len(Y))]

def print_table(X, Y, Z, exact, R):
    print(f"{'k':>3} | {'x_k':>7} | {'y_k':>14} | {'z_k':>14} | {'y_ист':>14} | "
          f"{'Погрешность':>12} | {'Рунге-Ромберг':>13}")
    errors = [abs(exact(X[k]) - Y[k]) for k in range(len(X))]
    for k in range(len(X)):
        rr = f"{R[k]:13.3e}" if R[k] is not None else f"{'-':>13}"
        print(f"{k:3d} | {X[k]:7.3f} | {Y[k]:14.9f} | {Z[k]:14.9f} | "
              f"{exact(X[k]):14.9f} | {errors[k]:12.3e} | {rr}")
    print(f"Максимальная погрешность: {max(errors):.3e}")
    print(f"Максимальная оценка Рунге-Ромберга: {max(r for r in R if r is not None):.3e}")

def main():
    eq_str, y0, z0, a, b, h, exact_str = read_input('input1.txt')
    f, g, exact = prepare_functions(eq_str, exact_str)
    if round((b - a) / h) % 2:
        raise ValueError("Для оценки Рунге-Ромберга число интервалов должно быть чётным")
    methods = [("Метод Эйлера", euler_method, 1), ("Метод Рунге-Кутты", runge_kutta_method, 4), ("Метод Адамса", adams_method, 4)]
    for name, method, p in methods:
        print(f"\n{name}, шаг h = {h}")
        X, Y, Z = method(f, g, a, b, y0, z0, h)
        _, Y2, _ = method(f, g, a, b, y0, z0, 2 * h)
        print_table(X, Y, Z, exact, runge_romberg(Y, Y2, p))

if __name__ == "__main__":
    main()