import math
from sympy import symbols, sympify, lambdify, diff, expand
import matplotlib.pyplot as plt

def read_input(filename):
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    func_str = lines[0]
    nodes_a = [float(x) for x in lines[1].split()]
    nodes_b = [float(x) for x in lines[2].split()]
    x_star = float(lines[3])
    return func_str, nodes_a, nodes_b, x_star

def prepare_funcs(func_str):
    x = symbols('x')
    expr = sympify(func_str.replace('^', '**'))
    d4_expr = diff(expr, x, 4)
    f = lambdify(x, expr, modules=['math'])
    df4 = lambdify(x, d4_expr, modules=['math'])
    return f, df4, expr, x

def prepare_tables(f, nodes):
    return [f(x) for x in nodes]

def lagrange_interpolation(x, y, x_star):
    n = len(x)
    result = 0.0
    for i in range(n):
        term = y[i]
        for j in range(n):
            if i != j:
                term *= (x_star - x[j]) / (x[i] - x[j])
        result += term
    return result

def get_lagrange_poly_str(x, y, sym_x):
    n = len(x)
    poly = 0
    for i in range(n):
        term = y[i]
        for j in range(n):
            if i != j:
                term *= (sym_x - x[j]) / (x[i] - x[j])
        poly += term
    return expand(poly)

def get_divided_differences(x, y):
    n = len(x)
    F = [[0.0] * n for _ in range(n)]
    for i in range(n):
        F[i][0] = y[i]
    for j in range(1, n):
        for i in range(n - j):
            F[i][j] = (F[i + 1][j - 1] - F[i][j - 1]) / (x[i + j] - x[i])
    return F

def print_divided_differences_table(F, x):
    n = len(x)
    print("\nТаблица разделенных разностей:")
    header = f"{'xi':>8} | {'fi':>8} "
    for j in range(1, n):
        header += f"| {j}-й пор. "
    print(header)
    print("-" * len(header))
    for i in range(n):
        row_str = f"{x[i]:8.2f} | {F[i][0]:8.4f} "
        for j in range(1, n - i):
            row_str += f"| {F[i][j]:8.4f} "
        print(row_str)

def newton_interpolation(x, y, x_star):
    F = get_divided_differences(x, y)
    n = len(x)
    result = F[0][n - 1]
    for i in range(n - 2, -1, -1):
        result = result * (x_star - x[i]) + F[0][i]
    return result

def get_newton_poly_str(x, y, sym_x):
    F = get_divided_differences(x, y)
    n = len(x)
    poly = F[0][0]
    term = 1
    for i in range(1, n):
        term *= (sym_x - x[i-1])
        poly += F[0][i] * term
    return expand(poly)

def estimate_error(x, x_star, df4, true_value, val_interp):
    all_points = x + [x_star]
    min_x = min(all_points)
    max_x = max(all_points)
    M = max(abs(df4(min_x)), abs(df4(max_x)))
    omega = 1.0
    for xi in x:
        omega *= (x_star - xi)
    omega = abs(omega)
    n = len(x)
    theoretical = M * omega / math.factorial(n)
    actual = abs(true_value - val_interp)
    return theoretical, M, omega, actual

def plot_results(f, x_nodes, y_nodes, x_star, f_expr):
    min_x = min(x_nodes)
    max_x = max(x_nodes)
    num_points = 500
    x_plot = [min_x + (max_x - min_x) * i / (num_points - 1) for i in range(num_points)]
    y_plot_f = [f(val) for val in x_plot]
    y_plot_lag = [lagrange_interpolation(x_nodes, y_nodes, val) for val in x_plot]
    y_plot_new = [newton_interpolation(x_nodes, y_nodes, val) for val in x_plot]
    plt.figure(figsize=(10, 6))
    plt.plot(x_plot, y_plot_f, 'k-', linewidth=2, label='Исходная функция f(x)')
    plt.plot(x_plot, y_plot_lag, 'r--', linewidth=1.8, label='Многочлен Лагранжа')
    plt.plot(x_plot, y_plot_new, 'b:', linewidth=2, label='Многочлен Ньютона')
    plt.plot(x_nodes, y_nodes, 'go', markersize=8, label='Узлы интерполяции')
    plt.axvline(x_star, color='magenta', linestyle='--', alpha=0.5)
    plt.plot(x_star, f(x_star), 'm*', markersize=13, label=f'Точка x* = {x_star}')
    plt.title(f'Интерполяция функции {f_expr}')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.xlim(min_x, max_x)
    plt.grid(True, alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

def main():
    func_str, nodes_a, nodes_b, x_star = read_input('input1.txt')
    f, df4, expr, sym_x = prepare_funcs(func_str)
    print(f"Исходная функция: y = {expr}")
    print(f"Заданная точка x* = {x_star}")
    for name, nodes in [("а", nodes_a), ("б", nodes_b)]:
        print(f"\nНабор узлов {name}:")
        y_nodes = prepare_tables(f, nodes)
        print("\n1. Исходные узлы интерполяции и значения функции:")
        print(f"   {'xi':>8} | {'yi':>8}")
        print("   " + "-" * 19)
        for xi, yi in zip(nodes, y_nodes):
            print(f"   {xi:8.4f} | {yi:8.4f}")
        lag_poly = get_lagrange_poly_str(nodes, y_nodes, sym_x)
        print(f"\n2. Интерполяционный многочлен Лагранжа:\n   L(x) = {lag_poly}")
        F = get_divided_differences(nodes, y_nodes)
        print_divided_differences_table(F, nodes)
        new_poly = get_newton_poly_str(nodes, y_nodes, sym_x)
        print(f"\n4. Интерполяционный многочлен Ньютона:\n   P(x) = {new_poly}")
        val_lag = lagrange_interpolation(nodes, y_nodes, x_star)
        val_new = newton_interpolation(nodes, y_nodes, x_star)
        true_val = f(x_star)
        print(f"\n5. Значение многочлена Лагранжа L(x*) = {val_lag:.8f}")
        print(f"6. Значение многочлена Ньютона P(x*)  = {val_new:.8f}")
        print(f"7. Точное значение функции f(x*)      = {true_val:.8f}")
        th_err, M, omega, actual_err = estimate_error(nodes, x_star, df4, true_val, val_lag)
        print("\n8. Погрешность интерполяции:")
        print(f"   Фактическая: {actual_err:.4e}")
        print(f"   Теоретическая оценка (по ф-ле 3.9): <= {th_err:.4e}")
        diff_methods = abs(val_lag - val_new)
        print(f"\n9. Разность между результатами (Лагранж - Ньютон): {diff_methods:.4e}")
        print("\nПостроение графика...")
    plot_results(f, nodes_a, prepare_tables(f, nodes_a), x_star, expr)

if __name__ == "__main__":
    main()