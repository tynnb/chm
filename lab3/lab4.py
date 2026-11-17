def read_input(filename):
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    x = [float(val) for val in lines[0].split()]
    y = [float(val) for val in lines[1].split()]
    x_star = float(lines[2])
    if len(x) != len(y):
        raise ValueError("Количество X и Y не совпадает!")
    return x, y, x_star

def print_table(x, y):
    n = len(x)
    print("1. Исходная таблица значений функции:")
    print(f"   {'i':<3} | {'xi':>6} | {'yi':>9}")
    print("   " + "-" * 23)
    for i in range(n):
        print(f"   {i:<3} | {x[i]:6.1f} | {y[i]:9.4f}")
    print()

def get_nodes_for_derivative(x, x_star):
    n = len(x)
    if abs(x_star - x[0]) < 1e-9:
        return 0, 1, 2
    if abs(x_star - x[-1]) < 1e-9:
        return n-3, n-2, n-1
    idx = -1
    for i in range(n - 1):
        if x[i] <= x_star <= x[i+1]:
            idx = i
            break 
    if idx == -1:
        return None
    if abs(x_star - x[idx]) < 1e-9:
        if idx == 0: return 0, 1, 2
        if idx == n-1: return n-3, n-2, n-1
        return idx - 1, idx, idx + 1
    if idx + 2 < n:
        return idx, idx + 1, idx + 2
    else:
        return idx - 1, idx, idx + 1

def compute_3pt_derivatives(x0, y0, x1, y1, x2, y2, x_star):
    f01 = (y1 - y0) / (x1 - x0)
    f12 = (y2 - y1) / (x2 - x1)
    f012 = (f12 - f01) / (x2 - x0)
    d1 = f01 + f012 * (2 * x_star - x0 - x1)
    d2 = 2 * f012
    return d1, d2

def main():
    try:
        x, y, x_star = read_input('input4.txt')
    except FileNotFoundError:
        print("Ошибка: файл input4.txt не найден.")
        return
    except Exception as e:
        print(f"Ошибка чтения: {e}")
        return
    
    print_table(x, y)
    print(f"2. Точка вычисления: X* = {x_star}")
    
    nodes_idx = get_nodes_for_derivative(x, x_star)
    if nodes_idx is None:
        print("Ошибка: точка X* вне диапазона узлов.")
        return 
    
    i0, i1, i2 = nodes_idx
    x0, x1, x2 = x[i0], x[i1], x[i2]
    y0, y1, y2 = y[i0], y[i1], y[i2]
    
    print("\n3. Узлы, использованные для вычисления производных (по 3 точкам):")
    print(f"   x_{i0}={x0:.1f}, x_{i1}={x1:.1f}, x_{i2}={x2:.1f}")
    
    d1_3pt, d2_3pt = compute_3pt_derivatives(x0, y0, x1, y1, x2, y2, x_star)
    
    print(f"\n4. Значение первой производной: f'({x_star}) ≈ {d1_3pt:.6f}")
    print(f"5. Значение второй производной: f''({x_star}) ≈ {d2_3pt:.6f}")

if __name__ == "__main__":
    main()