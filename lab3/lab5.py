import math
from sympy import symbols, sympify, integrate, lambdify

def read_input(filename):
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    func_str = lines[0]
    a, b = map(float, lines[1].split())
    h1, h2 = map(float, lines[2].split())
    return func_str, a, b, h1, h2

def left_rect(f, a, b, h):
    n = int(round((b - a) / h))
    s = 0.0
    for i in range(n):
        s += f(a + i * h)
    return s * h

def right_rect(f, a, b, h):
    n = int(round((b - a) / h))
    s = 0.0
    for i in range(1, n + 1):
        s += f(a + i * h)
    return s * h

def mid_rect(f, a, b, h):
    n = int(round((b - a) / h))
    s = 0.0
    for i in range(n):
        s += f(a + i * h + h / 2.0)
    return s * h

def trapezoids(f, a, b, h):
    n = int(round((b - a) / h))
    s = (f(a) + f(b)) / 2.0
    for i in range(1, n):
        s += f(a + i * h)
    return s * h

def simpson(f, a, b, h):
    n = int(round((b - a) / h))
    if n % 2 != 0:
        return None
    s = f(a) + f(b)
    for i in range(1, n):
        if i % 2 == 0:
            s += 2 * f(a + i * h)
        else:
            s += 4 * f(a + i * h)
    return s * h / 3.0

def runge_romberg(F_h, F_2h, p):
    return F_h + (F_h - F_2h) / (2**p - 1)

def main():
    try:
        func_str, a, b, h1, h2 = read_input('input5.txt')
    except Exception as e:
        print(f"Ошибка чтения файла: {e}")
        return
    x_sym = symbols('x')
    try:
        expr = sympify(func_str.replace('^', '**'))
        f = lambdify(x_sym, expr, modules=['math'])
    except Exception as e:
        print(f"Ошибка в записи функции: {e}")
        return
    try:
        exact_val_sym = integrate(expr, (x_sym, a, b))
        exact_val = float(exact_val_sym.evalf())
    except Exception:
        print("Не удалось вычислить интеграл аналитически.")
        exact_val = None
    print(f"Функция: y = {func_str}")
    print(f"Отрезок: [{a}, {b}]")
    print(f"Шаги: h1 = {h1}, h2 = {h2}")
    if exact_val is not None:
        print(f"Точное значение интеграла (аналитика): {exact_val:.8f}")
    print()
    methods = [
        ("Левые прямоугольники", left_rect, 1),
        ("Правые прямоугольники", right_rect, 1),
        ("Средние прямоугольники", mid_rect, 2),
        ("Трапеции", trapezoids, 2),
        ("Симпсон", simpson, 4)
    ]
    print(f"{'Метод':<25} | {'p':<2} | {'F(h1)':<12} | {'F(h2)':<12} | {'Уточнение Рунге':<16} | {'Погрешность (h2)':<15}")
    print("-" * 105)
    best_method = ""
    min_error = float('inf')
    for name, method, p in methods:
        F_h1 = method(f, a, b, h1)
        F_h2 = method(f, a, b, h2)
        if F_h1 is None or F_h2 is None:
            print(f"{name:<25} | {p:<2} | {'—':<12} | {'—':<12} | {'—':<16} | {'—':<15}")
            continue
        F_refined = runge_romberg(F_h2, F_h1, p)
        if exact_val is not None:
            error_h2 = abs(exact_val - F_h2)
            if error_h2 < min_error:
                min_error = error_h2
                best_method = name
        else:
            error_h2 = None
        err_str = f"{error_h2:.2e}" if error_h2 is not None else "—"
        print(f"{name:<25} | {p:<2} | {F_h1:<12.6f} | {F_h2:<12.6f} | {F_refined:<16.6f} | {err_str:<15}")
    print("\n" + "="*50)
    if exact_val is not None:
        print(f"Наиболее точный результат (по h2) дал метод: {best_method}")
        print(f"Его погрешность: {min_error:.2e}")
    else:
        print("Точное значение неизвестно, сравнение погрешностей невозможно.")

if __name__ == "__main__":
    main()