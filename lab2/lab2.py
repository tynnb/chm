from sympy import symbols, sympify, lambdify
import matplotlib.pyplot as plt
import numpy as np

def gauss_solve(A, b):
    n = len(A)
    A = [row[:] for row in A]
    b = b[:]
    for i in range(n):
        max_row = max(range(i, n), key=lambda k: abs(A[k][i]))
        A[i], A[max_row] = A[max_row], A[i]
        b[i], b[max_row] = b[max_row], b[i]
        for j in range(i, n):
            A[i][j] /= A[i][i]
        b[i] /= A[i][i]
        for k in range(i + 1, n):
            factor = A[k][i]
            for j in range(i, n):
                A[k][j] -= factor * A[i][j]
            b[k] -= factor * b[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = b[i] - sum(A[i][j] * x[j] for j in range(i + 1, n))
    return x

def newton_system(f_list, J_list, x0, eps, max_iter=50):
    n = len(x0)
    x = list(x0)
    print(f"  {'k':<3} | {'x':<30} | {'Погрешность':<15}")
    for k in range(max_iter):
        F = [f(*x) for f in f_list]
        J = [[J_list[i][j](*x) for j in range(n)] for i in range(n)]    
        dx = gauss_solve(J, [-val for val in F])
        x_new = [x[i] + dx[i] for i in range(n)]
        diff = max(abs(x_new[i] - x[i]) for i in range(n))    
        print(f"  {k+1:<3} | {str([round(v, 6) for v in x_new]):<30} | {diff:.2e}")
        if diff < eps:
            return x_new  
        x = x_new
    return x

def simple_iteration_system(f_list, J_list, x0, eps, max_iter=200):
    n = len(x0)
    x = list(x0)
    J0 = [[J_list[i][j](*x) for j in range(n)] for i in range(n)]
    max_row_sum = max(sum(abs(val) for val in row) for row in J0)
    lam = -1.0 / max_row_sum if max_row_sum > 1e-12 else -1.0
    print(f"  (Подобран параметр lambda = {lam:.4f})")
    print(f"  {'k':<3} | {'x':<30} | {'Погрешность':<15}")    
    for k in range(max_iter):
        F = [f(*x) for f in f_list]
        x_new = [x[i] + lam * F[i] for i in range(n)]
        diff = max(abs(x_new[i] - x[i]) for i in range(n))    
        print(f"  {k+1:<3} | {str([round(v, 6) for v in x_new]):<30} | {diff:.2e}")
        if diff < eps:
            return x_new         
        x = x_new
    return x

def plot_system(funcs, x0, root):
    center_x, center_y = root[0], root[1]
    x_vals = np.linspace(center_x - 1.5, center_x + 1.5, 400)
    y_vals = np.linspace(center_y - 1.5, center_y + 1.5, 400)
    X, Y = np.meshgrid(x_vals, y_vals)   
    plt.figure(figsize=(8, 6))
    colors = ['blue', 'red', 'green', 'purple']  
    for i, f in enumerate(funcs):
        Z = np.vectorize(lambda x, y: f(x, y))(X, Y)
        plt.contour(X, Y, Z, levels=[0], colors=colors[i % len(colors)], linewidths=2)
        plt.plot([], [], color=colors[i % len(colors)], label=f'Уравнение {i+1}')
    plt.axhline(0, color='black', linewidth=1)
    plt.axvline(0, color='black', linewidth=1)
    plt.plot(x0[0], x0[1], 'y*', markersize=14, markeredgecolor='black', label=f'x0 = {x0}')
    plt.plot(root[0], root[1], 'go', markersize=9, markeredgecolor='black', label=f'Корень = {[round(v, 5) for v in root]}')     
    plt.title('Графическое решение системы')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.show()

def main():
    with open('input2.txt', 'r') as file:
        lines = [line.strip() for line in file if line.strip()]    
    eq_strings = lines[:-2]
    x0 = [float(val) for val in lines[-2].split()]
    eps = float(lines[-1])
    n = len(eq_strings)
    symbols_list = symbols(f'x1:{n + 1}')
    funcs = [sympify(eq.replace('^', '**')) for eq in eq_strings]
    J_exprs = [[funcs[i].diff(symbols_list[j]) for j in range(n)] for i in range(n)]
    f_list = [lambdify(symbols_list, func, modules=['math']) for func in funcs]
    J_list = [[lambdify(symbols_list, J_exprs[i][j], modules=['math']) for j in range(n)] for i in range(n)]
    print("Система уравнений:")
    for eq in funcs:
        print(f"  {eq} = 0")
    print(f"Начальное приближение: {x0}")
    print(f"Точность: {eps}\n")
    print("Метод Ньютона")
    ans_newton = newton_system(f_list, J_list, x0, eps)
    print("Метод простых итераций")
    ans_simple = simple_iteration_system(f_list, J_list, x0, eps)
    if ans_newton:
        print(f"Метод Ньютона:          x = {[round(v, 6) for v in ans_newton]}")
    if ans_simple:
        print(f"Метод простых итераций: x = {[round(v, 6) for v in ans_simple]}")
    if ans_newton:
        plot_system(f_list, x0, ans_newton)

if __name__ == "__main__":
    main()