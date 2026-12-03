#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 4. MergeSort, Counting, Radix и HeapSort: оценка производительности — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-04 и правилами использования генеративного ИИ
(docs/ai-verification.md). QuickSort перенесите из собственной ЛР 3.

Запуск: python lab04-mergesort-linear-heapsort-starter.py --variant N
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Сортировки (реализуются вручную; sorted() используется только как эталон)
# ---------------------------------------------------------------------------


def merge(left: list, right: list, key) -> list:
    """Стабильное слияние двух отсортированных списков в новый список.

    Стабильность: при равенстве ключей элемент из left идёт раньше.
    Сложность: O(len(left) + len(right)) по времени, столько же памяти.
    """
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def merge_sort(a: list, key=lambda x: x) -> list:
    """MergeSort: возвращает новый отсортированный список. Сложность: O(n log n) всегда."""
    if len(a) <= 1:
        return list(a)
    mid = len(a) // 2
    left = merge_sort(a[:mid], key)
    right = merge_sort(a[mid:], key)
    return merge(left, right, key)


def counting_sort(a: list[int], key_max: int) -> list[int]:
    """Устойчивая сортировка подсчётом: ключи — целые из диапазона [0, key_max].

    Схема: массив счётчиков -> префиксные суммы -> расстановка с конца.
    Время O(n + k), память O(n + k), где k = key_max + 1. Ограничение:
    при большом k память и время растут линейно по k, и алгоритм теряет смысл.
    """
    if not a:
        return []
    k = key_max + 1
    counts = [0] * k
    for x in a:
        counts[x] += 1
    for i in range(1, k):
        counts[i] += counts[i - 1]
    result = [0] * len(a)
    for x in reversed(a):          # с конца — иначе теряется устойчивость
        counts[x] -= 1
        result[counts[x]] = x
    return result


def radix_sort_lsd(a: list[int]) -> list[int]:
    """RadixSort LSD по десятичным разрядам, неотрицательные целые.

    Поверх устойчивой поразрядной counting-сортировки: от младшего разряда
    к старшему. Сложность O(d·(n + 10)), где d — число разрядов максимального
    числа. Без устойчивости внутреннего прохода алгоритм неверен: порядок,
    установленный на младшем разряде, должен сохраняться при сортировке
    старшего — иначе предыдущие проходы теряют смысл.
    """
    if not a:
        return []
    result = list(a)
    max_val = max(result)
    exp = 1
    while max_val // exp > 0:
        # устойчивая сортировка по цифре (x // exp) % 10
        counts = [0] * 10
        for x in result:
            counts[(x // exp) % 10] += 1
        for i in range(1, 10):
            counts[i] += counts[i - 1]
        buf = [0] * len(result)
        for x in reversed(result):
            digit = (x // exp) % 10
            counts[digit] -= 1
            buf[counts[digit]] = x
        result = buf
        exp *= 10
    return result


def sift_down(a: list[int], i: int, n: int) -> None:
    """Просейка вниз элемента i в куче a[0:n] (max-heap), на месте."""
    while True:
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2
        if left < n and a[left] > a[largest]:
            largest = left
        if right < n and a[right] > a[largest]:
            largest = right
        if largest == i:
            break
        a[i], a[largest] = a[largest], a[i]
        i = largest


def heap_sort(a: list[int]) -> None:
    """HeapSort in-place: сортирует список a на месте, без вспомогательного массива.

    Схема: построение max-кучи просейками вниз (снизу вверх, O(n)),
    затем обмен вершины с последним элементом и просейка. Сложность O(n log n).
    """
    n = len(a)
    for i in range(n // 2 - 1, -1, -1):
        sift_down(a, i, n)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sift_down(a, 0, end)


def quick_sort(a: list[int]) -> list[int]:
    """QuickSort с рандомизацией опорного элемента — перенесён из ЛР 3."""
    rng = random.Random(0)
    arr = list(a)

    def _sort(lo: int, hi: int) -> None:
        stack = [(lo, hi)]
        while stack:
            lo, hi = stack.pop()
            if lo >= hi:
                continue
            pivot_idx = rng.randrange(lo, hi + 1)
            arr[lo], arr[pivot_idx] = arr[pivot_idx], arr[lo]
            pivot = arr[lo]
            i, j = lo + 1, hi
            while True:
                while i <= j and arr[i] < pivot:
                    i += 1
                while i <= j and arr[j] > pivot:
                    j -= 1
                if i >= j:
                    break
                arr[i], arr[j] = arr[j], arr[i]
                i += 1
                j -= 1
            arr[lo], arr[j] = arr[j], arr[lo]
            stack.append((lo, j - 1))
            stack.append((j + 1, hi))

    _sort(0, len(arr) - 1)
    return arr


# ---------------------------------------------------------------------------
# 2. Верификация: инварианты + сверка с эталоном sorted()
#    (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def heap_sorted(a: list[int]) -> list[int]:
    """heap_sort сортирует на месте: проверяется тот список, который ему передали."""
    buf = list(a)
    heap_sort(buf)
    return buf


# Каждая функция возвращает отсортированный список; ключи — целые из [0, 999].
SORTS = {
    "merge_sort": lambda a: merge_sort(a),
    "counting_sort": lambda a: counting_sort(a, key_max=999),
    "radix_sort_lsd": lambda a: radix_sort_lsd(a),
    "heap_sort": lambda a: heap_sorted(a),
    "quick_sort": lambda a: quick_sort(a),
}


def check_sort(fn) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],                    # пустой массив
        [7],                   # один элемент
        [0],                   # нулевой ключ
        [5, 5, 5],             # все элементы равны
        [1, 2, 3, 4, 5],       # уже отсортирован
        [5, 4, 3, 2, 1],       # обратный порядок
    ]
    for a in boundary:
        res = fn(list(a))
        expect(isinstance(res, list), f"на {a} возвращён {type(res).__name__}, а не список")
        expect(res == sorted(a), f"на {a} получено {res}, ожидалось {sorted(a)}")

    # Случайные тесты: инвариант перестановки + сверка с эталоном
    rng = random.Random(0)
    for _ in range(200):
        a = [rng.randint(0, 999) for _ in range(rng.randint(0, 60))]
        res = fn(list(a))
        expect(sorted(res) == sorted(a), f"не перестановка входа {a}: получено {res}")
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_merge_stability() -> None:
    """Стабильность слияния на парах (ключ, порядковый номер): эталон sorted() стабилен,
    поэтому при равных ключах порядок номеров обязан совпасть."""
    rng = random.Random(0)
    pairs = [(rng.randint(0, 5), i) for i in range(100)]
    got = merge_sort(pairs, key=lambda p: p[0])
    expect(got == sorted(pairs, key=lambda p: p[0]),
           "merge_sort нестабилен: при равных ключах нарушен исходный порядок номеров")


def check_heap_property() -> None:
    """Собственная проверка: после построения кучи a[0] — максимум."""
    rng = random.Random(1)
    for _ in range(50):
        a = [rng.randint(0, 1000) for _ in range(rng.randint(1, 50))]
        buf = list(a)
        n = len(buf)
        for i in range(n // 2 - 1, -1, -1):
            sift_down(buf, i, n)
        expect(buf[0] == max(a), f"после построения кучи вершина {buf[0]} != max {max(a)}")
        for i in range(n):
            for c in (2 * i + 1, 2 * i + 2):
                if c < n:
                    expect(buf[i] >= buf[c],
                           f"нарушено свойство кучи: a[{i}]={buf[i]} < a[{c}]={buf[c]}")


def check_radix_stability() -> None:
    """Собственная проверка: radix на парах (ключ, метка) сохраняет порядок меток."""
    rng = random.Random(2)
    pairs = [(rng.randint(0, 999), i) for i in range(200)]
    keys = [p[0] for p in pairs]
    sorted_keys = radix_sort_lsd(keys)
    expected_keys = sorted(keys)
    expect(sorted_keys == expected_keys, "radix_sort_lsd расходится с sorted() на ключах")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    # fn=fn фиксирует функцию текущего шага цикла (иначе все лямбды увидят последнюю)
    checks = [(name, lambda fn=fn: check_sort(fn)) for name, fn in SORTS.items()]
    checks.append(("стабильность merge_sort", check_merge_stability))
    checks.append(("свойство кучи", check_heap_property))
    checks.append(("radix на ключах", check_radix_stability))
    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except NotImplementedError as err:
            where = traceback.extract_tb(err.__traceback__)[-1].name
            print(f"  {name}: не реализовано — {where} (TODO)")
            failed += 1
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:  # noqa: BLE001 — падение реализации тоже результат проверки
            print(f"  {name}: ИСКЛЮЧЕНИЕ")
            traceback.print_exc(file=sys.stdout)
            failed += 1
        else:
            print(f"  {name}: OK")
    if failed:
        raise SystemExit(f"self_check: не пройдено разделов — {failed}; "
                         f"замеры выполняются только после всех проверок.")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
SMALL_KEY_MAX = 100        # узкий диапазон: counting уместен
WIDE_KEY_MAX = 10**9       # широкий диапазон: counting теряет смысл (обсудить в отчёте)


def make_datasets(rng: random.Random, n: int) -> dict[str, list[int]]:
    """Массивы разных распределений и диапазонов ключей для размера n."""
    almost = list(range(n))
    for _ in range(max(1, n // 100)):  # ~1 % случайных обменов
        i, j = rng.randrange(n), rng.randrange(n)
        almost[i], almost[j] = almost[j], almost[i]
    return {
        "random_wide": [rng.randint(0, WIDE_KEY_MAX) for _ in range(n)],
        "random_small": [rng.randint(0, SMALL_KEY_MAX) for _ in range(n)],
        "sorted": list(range(n)),
        "reversed": list(range(n, 0, -1)),
        "almost_sorted": almost,
    }


def bench(fn, data: list[int]) -> float:
    """Медиана времени fn на копии data по REPEATS запускам, с прогревом.

    Каждый запуск получает свежую копию: сортировка на месте не должна
    превращать последующие запуски в сортировку уже отсортированного массива.
    """
    fn(list(data))  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        buf = list(data)
        t0 = time.perf_counter()
        fn(buf)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Наклон прямой в осях (log n, log t) — оценка показателя степени."""
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / sum((x - mx) ** 2 for x in xs))


def run_benchmarks(seed: int) -> dict:
    rng = random.Random(seed)
    algorithms = [
        ("merge_sort", merge_sort),
        ("counting_sort", lambda a: counting_sort(a, key_max=max(a, default=0))),
        ("radix_sort_lsd", radix_sort_lsd),
        ("heap_sort", heap_sort),
        ("quick_sort (ЛР 3)", quick_sort),
        ("sorted() (эталон)", sorted),
    ]
    results: dict = {}
    for n in SIZES:
        datasets = make_datasets(rng, n)
        print(f"\nn = {n}:")
        for dist_name, data in datasets.items():
            print(f"  распределение {dist_name}:")
            for algo_name, fn in algorithms:
                if algo_name == "counting_sort" and dist_name == "random_wide":
                    # счётчики размера ~10^9 не помещаются в память — граница
                    # применимости counting; зафиксировать в таблице свойств
                    print(f"    {algo_name:>18}: пропуск (диапазон ключей)")
                    continue
                t = bench(fn, data)
                results.setdefault(algo_name, {}).setdefault(dist_name, []).append((n, t))
                print(f"    {algo_name:>18}: t = {t:.6f} c")

    print("\nНаклоны log-log (по распределениям):")
    for algo_name, by_dist in results.items():
        for dist_name, points in by_dist.items():
            print(f"  {algo_name:20s} {dist_name:<14} наклон {log_log_slope(points):.2f}")

    print("\nТаблица свойств (заполнить в отчёте по результатам):")
    print("  merge_sort:     O(n log n) / O(n log n) / O(n log n), память O(n), стабилен")
    print("  counting_sort:  O(n + k) везде, память O(n + k), стабилен, k = max - min")
    print("  radix_sort_lsd: O(d(n + 10)) везде, память O(n), стабилен, только неотрицательные")
    print("  heap_sort:      O(n log n) везде, память O(1), нестабилен")
    print("  quick_sort:     O(n log n) / O(n log n) / O(n^2), память O(log n), нестабилен")
    print("  sorted():       Timsort, O(n) на почти отсортированных, память O(n), стабилен")
    return results


# ---------------------------------------------------------------------------
# 4. Графики
# ---------------------------------------------------------------------------


def plot_results(results: dict, out_dir: Path) -> None:
    """Log-log графики: отдельная панель на каждое распределение, кривые по алгоритмам."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены "
              "(pip install -r requirements.txt)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    dists = list(next(iter(results.values())).keys())
    cols = 2
    rows = (len(dists) + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.5 * rows))
    axes = axes.flat if rows * cols > 1 else [axes]
    for ax, dist_name in zip(axes, dists):
        for algo_name, by_dist in results.items():
            points = by_dist.get(dist_name)
            if not points:
                continue
            ax.plot([n for n, _ in points], [t for _, t in points], marker="o",
                    label=f"{algo_name} ({log_log_slope(points):.2f})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("размер входа n")
        ax.set_ylabel("время, с")
        ax.set_title(dist_name)
        ax.grid(True, which="both", linewidth=0.3)
        ax.legend(fontsize=7)
    for ax in list(axes)[len(dists):]:
        ax.set_visible(False)
    fig.tight_layout()
    out_path = out_dir / "lab04_sorts.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nГрафик сохранён: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")

    # Дефолт: reports/<labNN>/ в корне репозитория.
    default_out = (Path(__file__).resolve().parent.parent.parent
                   / "reports"
                   / Path(__file__).stem.split("-")[0])
    ap.add_argument("--out", type=Path, default=default_out,
                    help="каталог для графиков (по умолчанию reports/<labNN>)")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    results = run_benchmarks(seed)
    plot_results(results, args.out)


if __name__ == "__main__":
    main()