import matplotlib.pyplot as plt

def read_input(filename):
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    nodes = [float(x) for x in lines[0].split()]
    values = [float(x) for x in lines[1].split()]
    x_star = float(lines[2])
    return nodes, values, x_star

def solve_tridiagonal(a, b, c, d):
    n = len(d)
    c_prime = [0.0] * n
    d_prime = [0.0] * n
    c_prime[0] = c[0] / b[0]
    d_prime[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * c_prime[i - 1]
        if i < n - 1:
            c_prime[i] = c[i] / denom
        d_prime[i] = (d[i] - a[i] * d_prime[i - 1]) / denom
    x = [0.0] * n
    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x

def build_spline(x, y):
    n = len(x) - 1
    h = [x[i + 1] - x[i] for i in range(n)]
    a = y[:-1]
    m = n - 1 
    if m == 0:
        return a, [0.0], [0.0, 0.0], [0.0]
    lower = [0.0] * m
    main = [0.0] * m
    upper = [0.0] * m
    rhs = [0.0] * m
    for i in range(m):
        main[i] = 2 * (h[i] + h[i + 1])
        if i > 0:
            lower[i] = h[i]
        if i < m - 1:
            upper[i] = h[i + 1]
        rhs[i] = 3 * ((y[i + 2] - y[i + 1]) / h[i + 1] - (y[i + 1] - y[i]) / h[i])
    c_inner = solve_tridiagonal(lower, main, upper, rhs)
    c = [0.0] + c_inner + [0.0]
    b = [0.0] * n
    d = [0.0] * n
    for i in range(n):
        b[i] = (y[i + 1] - y[i]) / h[i] - (h[i] * (c[i + 1] + 2 * c[i])) / 3.0
        d[i] = (c[i + 1] - c[i]) / (3.0 * h[i])
    return a, b, c, d

def evaluate_spline(x, a, b, c, d, x_val):
    n = len(x) - 1
    interval_idx = -1
    for i in range(n):
        if x[i] <= x_val <= x[i + 1]:
            interval_idx = i
            break
    if interval_idx == -1:
        return None, None
    i = interval_idx
    dx = x_val - x[i]
    result = a[i] + b[i] * dx + c[i] * (dx ** 2) + d[i] * (dx ** 3)
    return result, i

def plot_spline(x_nodes, y_nodes, a, b, c, d, x_star, y_star):
    plt.figure(figsize=(10, 6))
    plt.plot(x_nodes, y_nodes, 'go', markersize=8, label='Исходные узлы', zorder=5)
    for i in range(len(x_nodes) - 1):
        x_segment = []
        y_segment = []
        num_points = 50
        for j in range(num_points + 1):
            xi = x_nodes[i] + (x_nodes[i+1] - x_nodes[i]) * j / num_points
            dx = xi - x_nodes[i]
            yi = a[i] + b[i] * dx + c[i] * (dx ** 2) + d[i] * (dx ** 3)
            x_segment.append(xi)
            y_segment.append(yi)
        label = 'Кубический сплайн' if i == 0 else ""
        plt.plot(x_segment, y_segment, 'b-', linewidth=2, label=label)
    if y_star is not None:
        plt.plot(x_star, y_star, 'r*', markersize=12, label=f'Точка x* = {x_star}')
    plt.title('Кубический сплайн (нулевая кривизна на концах)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    nodes, values, x_star = read_input('input2.txt')
    print("1. Исходные узлы и значения функции:")
    print(f"   {'xi':>8} | {'fi':>8}")
    print("   " + "-" * 19)
    for xi, fi in zip(nodes, values):
        print(f"   {xi:8.2f} | {fi:8.4f}")
    a, b, c, d = build_spline(nodes, values)
    n_intervals = len(a)
    print("\n2. Коэффициенты сплайна для каждого участка:")
    print(f"   {'i':<3} | {'a_i':>10} | {'b_i':>10} | {'c_i':>10} | {'d_i':>10}")
    print("   " + "-" * 55)
    for i in range(n_intervals):
        print(f"   {i:<3} | {a[i]:10.4f} | {b[i]:10.4f} | {c[i]:10.4f} | {d[i]:10.4f}")
    print("\n3. Интервалы действия многочленов:")
    for i in range(n_intervals):
        print(f"   S_{i}(x) действует на [{nodes[i]:.2f}, {nodes[i+1]:.2f}]")
    val, idx = evaluate_spline(nodes, a, b, c, d, x_star)
    if val is not None:
        print(f"\n4. Значение сплайна в точке x* = {x_star}: S(x*) = {val:.6f}")
        print(f"5. Точка x* попадает в интервал №{idx} [{nodes[idx]:.2f}, {nodes[idx+1]:.2f}]")
    else:
        print(f"\n4. Ошибка: точка {x_star} вне диапазона узлов.")
    print("\n6. Проверка прохождения сплайна через исходные узлы:")
    print(f"   {'xi':>8} | {'S(xi)':>12} | {'fi':>8} | {'Разница':>10}")
    print("   " + "-" * 45)
    max_diff = 0.0
    for i in range(len(nodes)):
        s_val, _ = evaluate_spline(nodes, a, b, c, d, nodes[i])
        diff = abs(s_val - values[i])
        if diff > max_diff:
            max_diff = diff
        print(f"   {nodes[i]:8.2f} | {s_val:12.6f} | {values[i]:8.4f} | {diff:10.2e}")
    print(f"   Максимальное отклонение: {max_diff:.2e}")
    print("\n7. Проверка граничных условий (вторая производная на концах):")
    s_dd_left = 2 * c[0]
    s_dd_right = 2 * c[len(nodes) - 2] + 6 * d[len(nodes) - 2] * (nodes[-1] - nodes[-2])
    print(f"   S''(x_0) = {s_dd_left:.6e} (должно быть 0)")
    print(f"   S''(x_n) = {s_dd_right:.6e} (должно быть 0)")
    print("\nПостроение графика...")
    plot_spline(nodes, values, a, b, c, d, x_star, val)

if __name__ == "__main__":
    main()