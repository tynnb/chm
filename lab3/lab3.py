import matplotlib.pyplot as plt

def read_input(filename):
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    x = [float(val) for val in lines[0].split()]
    y = [float(val) for val in lines[1].split()]
    if len(x) != len(y):
        raise ValueError("Количество X и Y не совпадает!")
    return x, y

def gauss_solve(A, b):
    n = len(A)
    A = [row[:] for row in A]
    b = b[:]
    for i in range(n):
        max_row = i
        for k in range(i + 1, n):
            if abs(A[k][i]) > abs(A[max_row][i]):
                max_row = k
        A[i], A[max_row] = A[max_row], A[i]
        b[i], b[max_row] = b[max_row], b[i]
        for k in range(i + 1, n):
            factor = A[k][i] / A[i][i]
            for j in range(i, n):
                A[k][j] -= factor * A[i][j]
            b[k] -= factor * b[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, n):
            s -= A[i][j] * x[j]
        x[i] = s / A[i][i]
    return x

def least_squares(x, y, degree):
    n = len(x)
    m = degree + 1 
    A = [[0.0] * m for _ in range(m)]
    b = [0.0] * m
    for k in range(m):
        for j in range(m):
            A[k][j] = sum(x[i] ** (k + j) for i in range(n))
        b[k] = sum(y[i] * (x[i] ** k) for i in range(n))
    coeffs = gauss_solve(A, b)
    sum_sq_err = 0.0
    for i in range(n):
        f_val = sum(coeffs[k] * (x[i] ** k) for k in range(m))
        sum_sq_err += (f_val - y[i]) ** 2
    return coeffs, sum_sq_err

def format_poly(coeffs):
    s = f"{coeffs[0]:.4f}"
    for k in range(1, len(coeffs)):
        sign = "+" if coeffs[k] >= 0 else "-"
        s += f" {sign} {abs(coeffs[k]):.4f}*x"
        if k > 1:
            s += f"^{k}"
    return s

def plot_graph(x, y, c1, c2, c3):
    min_x, max_x = min(x), max(x)
    x_plot = [min_x + (max_x - min_x) * i / 100 for i in range(101)]
    y1 = [sum(c1[k] * (xi ** k) for k in range(len(c1))) for xi in x_plot]
    y2 = [sum(c2[k] * (xi ** k) for k in range(len(c2))) for xi in x_plot]
    y3 = [sum(c3[k] * (xi ** k) for k in range(len(c3))) for xi in x_plot]
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, 'ko', label='Исходные данные', markersize=7, zorder=5)
    plt.plot(x_plot, y1, 'b-', label=f'P1(x) = {format_poly(c1)}', linewidth=2)
    plt.plot(x_plot, y2, 'r--', label=f'P2(x) = {format_poly(c2)}', linewidth=2)
    plt.plot(x_plot, y3, 'g-.', label=f'P3(x) = {format_poly(c3)}', linewidth=2)
    plt.title('Аппроксимация методом наименьших квадратов')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    try:
        x, y = read_input('input3.txt')
    except FileNotFoundError:
        print("Ошибка: файл input3.txt не найден.")
        return
    except Exception as e:
        print(f"Ошибка чтения данных: {e}")
        return
    n = len(x)
    print(f"Количество точек: {n}\n")
    
    c1, err1 = least_squares(x, y, 1)
    print("1. Многочлен 1-й степени:")
    print(f"   Коэффициенты: a0 = {c1[0]:.4f}, a1 = {c1[1]:.4f}")
    print(f"   P1(x) = {format_poly(c1)}")
    print(f"   Сумма квадратов ошибок (MSE1): {err1:.6f}\n")
    
    c2, err2 = least_squares(x, y, 2)
    print("2. Многочлен 2-й степени:")
    print(f"   Коэффициенты: a0 = {c2[0]:.4f}, a1 = {c2[1]:.4f}, a2 = {c2[2]:.4f}")
    print(f"   P2(x) = {format_poly(c2)}")
    print(f"   Сумма квадратов ошибок (MSE2): {err2:.6f}\n")
    
    c3, err3 = least_squares(x, y, 3)
    print("3. Многочлен 3-й степени:")
    print(f"   Коэффициенты: a0 = {c3[0]:.4f}, a1 = {c3[1]:.4f}, a2 = {c3[2]:.4f}, a3 = {c3[3]:.4f}")
    print(f"   P3(x) = {format_poly(c3)}")
    print(f"   Сумма квадратов ошибок (MSE3): {err3:.6f}\n")
    
    print("4. Сравнение ошибок:")
    min_err = min(err1, err2, err3)
    if min_err == err1:
        print("   Многочлен 1-й степени лучше приближает данные.")
    elif min_err == err2:
        print("   Многочлен 2-й степени лучше приближает данные.")
    else:
        print("   Многочлен 3-й степени лучше приближает данные.")
    print(f"   Наименьшая сумма квадратов ошибок: {min_err:.6f}\n")
    
    print("Построение графика...")
    plot_graph(x, y, c1, c2, c3)

if __name__ == "__main__":
    main()