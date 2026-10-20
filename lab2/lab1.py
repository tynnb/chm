from sympy import symbols, sympify, lambdify, diff
import matplotlib.pyplot as plt
import numpy as np

def read_input(filename):
    with open(filename, 'r') as file:
        lines = [line.strip() for line in file if line.strip()]
    return lines[0], float(lines[1]), float(lines[2])

def prepare_functions(eq_str):
    x = symbols('x')
    expr = sympify(eq_str.replace('^', '**'))
    d_expr = diff(expr, x)
    dd_expr = diff(d_expr, x)
    return (lambdify(x, expr, modules=['math']),
            lambdify(x, d_expr, modules=['math']),
            lambdify(x, dd_expr, modules=['math']), expr)

def plot_graph(eq_str, f, x0, root):
    x_vals = np.linspace(x0 - 2, x0 + 2, 400)
    y_vals = [f(val) if abs(val) < 1e6 else np.nan for val in x_vals]
    
    plt.figure(figsize=(8, 5))
    plt.plot(x_vals, y_vals, label=f'f(x) = {eq_str}', color='blue')
    plt.axhline(0, color='black', linewidth=1)
    plt.axvline(0, color='black', linewidth=1)
    plt.plot(x0, f(x0), 'y*', markersize=12, label=f'x0 = {x0}')
    plt.plot(root, 0, 'go', markersize=8, label=f'Корень = {root:.5f}')
    
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.title('График функции и найденный корень')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.ylim(-10, 10) 
    plt.legend()
    plt.show()

def newton_method(f, df, x0, eps, max_iter=100):
    history = []
    x_old = x0
    for k in range(max_iter):
        fx, dfx = f(x_old), df(x_old)
        if abs(dfx) < 1e-14:
            return None, history
        x_new = x_old - fx / dfx
        diff = abs(x_new - x_old)
        history.append((k + 1, x_new, diff, abs(f(x_new))))
        if diff < eps:
            return x_new, history
        x_old = x_new
    return x_old, history

def simple_iteration_method(f, df, x0, eps, max_iter=1000):
    dfx0 = df(x0)
    lam = (1.0 if dfx0 >= 0 else -1.0) / abs(dfx0)
    q = abs(1 - lam * dfx0)
    stop_criteria = ((1 - q) / q) * eps if q > 1e-6 else eps
    history = []
    x_old = x0
    for k in range(max_iter):
        x_new = x_old - lam * f(x_old)
        diff = abs(x_new - x_old)
        history.append((k + 1, x_new, diff, abs(f(x_new))))
        if diff < stop_criteria:
            return x_new, history
        x_old = x_new
    return x_old, history

def print_table(history):
    print(f"  {'k':>3} | {'x_k':>16} | {'|x_k - x_(k-1)|':>18} | {'|f(x_k)|':>12}")
    for k, xk, dx, res in history:
        print(f"  {k:>3} | {xk:>16.10f} | {dx:>18.3e} | {res:>12.3e}")
    print()

def main():
    eq_str, x0, eps = read_input('input1.txt')
    f, df, ddf, expr = prepare_functions(eq_str)
    print(f"Уравнение: {expr} = 0")
    print(f"Начальное приближение x0 = {x0}, точность eps = {eps}\n")
    print("Метод Ньютона")
    root_n, hist_n = newton_method(f, df, x0, eps)
    if root_n is not None:
        print_table(hist_n)
        print(f"Корень: x = {root_n:.10f}\n")
        plot_graph(eq_str, f, x0, root_n)
    else:
        print("Метод не сошелся.\n")
    print("Метод простой итерации")
    root_s, hist_s = simple_iteration_method(f, df, x0, eps)
    if root_s is not None:
        print_table(hist_s)
        print(f"Корень: x = {root_s:.10f}\n")
    else:
        print("Метод не сошелся.\n")

if __name__ == "__main__":
    main()