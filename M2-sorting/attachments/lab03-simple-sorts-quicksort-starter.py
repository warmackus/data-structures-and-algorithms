#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 3. Простые сортировки и QuickSort с рандомизацией — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-03 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск: python lab03-simple-sorts-quicksort-starter.py --variant N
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
# 1. Простые сортировки со счётчиками (сортируют КОПИЮ входа, вход не меняют)
#    Каждая функция возвращает кортеж: (отсортированный список,
#    число сравнений ключей, число обменов/перемещений элементов).
# ---------------------------------------------------------------------------


def bubble_sort(a: list) -> tuple[list, int, int]:
    """Сортировка пузырьком. Сложность: O(n²) в среднем и худшем, O(n) на упорядоченном.

    Подсказка: досрочный выход, если за проход не было ни одного обмена, —
    именно он даёт лучший случай на упорядоченном входе.
    """
    arr = list(a)
    n = len(arr)
    comparisons = 0
    swaps = 0
    for i in range(n):
        swapped = False
        for j in range(n - 1 - i):
            comparisons += 1
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swaps += 1
                swapped = True
        if not swapped:
            break
    return arr, comparisons, swaps


def insertion_sort(a: list) -> tuple[list, int, int]:
    """Сортировка вставками. Лучший случай O(n) на упорядоченном, худший O(n²) на обратном."""
    arr = list(a)
    comparisons = 0
    moves = 0
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0:
            comparisons += 1
            if arr[j] > key:
                arr[j + 1] = arr[j]
                moves += 1
                j -= 1
            else:
                break
        arr[j + 1] = key
        moves += 1
    return arr, comparisons, moves


def selection_sort(a: list) -> tuple[list, int, int]:
    """Сортировка выбором. Θ(n²) сравнений на любом входе — не зависит от данных."""
    arr = list(a)
    n = len(arr)
    comparisons = 0
    swaps = 0
    for i in range(n):
        min_idx = i
        for j in range(i + 1, n):
            comparisons += 1
            if arr[j] < arr[min_idx]:
                min_idx = j
        if min_idx != i:
            arr[i], arr[min_idx] = arr[min_idx], arr[i]
            swaps += 1
    return arr, comparisons, swaps


# ---------------------------------------------------------------------------
# 2. QuickSort с рандомизированным опорным элементом
# ---------------------------------------------------------------------------


def quick_sort(a: list, rng: random.Random | None = None) -> list:
    """QuickSort с выбором опорного через rng.randrange. Возвращает новый список.

    Сложность: в среднем O(n log n), в худшем O(n²) — но рандомизация делает
    худший случай маловероятным на любом фиксированном входе. rng передаётся
    снаружи, чтобы запуск был воспроизводим по seed варианта.
    """
    if rng is None:
        rng = random.Random()
    arr = list(a)

    def _sort(lo: int, hi: int) -> None:
        # итеративный стек вместо рекурсии — защита от переполнения на n=10^5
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
# 3. Демонстрация стабильности на парах (ключ, метка)
# ---------------------------------------------------------------------------


def _sort_pairs(fn, pairs: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Отсортировать пары по ключу (только p[0]) и вернуть результат."""
    keys = [p[0] for p in pairs]
    sorted_keys, _, _ = fn(keys) if fn in (bubble_sort, insertion_sort, selection_sort) \
        else (fn(keys), 0, 0)
    # Восстанавливаем пары: для стабильных сортировок метки при равных ключах
    # сохранят исходный порядок. Здесь мы сортируем сами пары, чтобы увидеть
    # поведение алгоритма, а не реконструкцию.
    return _sort_pairs_direct(fn, pairs)


def _sort_pairs_direct(fn, pairs: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Прямая сортировка пар: ключ сравнения — только p[0]."""
    import functools
    key_fn = functools.cmp_to_key(lambda x, y: (x[0] > y[0]) - (x[0] < y[0]))
    if fn is quick_sort:
        # QuickSort в заготовке работает со списком; для пар используем
        # отдельную реализацию с тем же рандомизированным выбором опоры.
        return _quick_sort_pairs(pairs, random.Random(0))
    arr = list(pairs)
    if fn is bubble_sort:
        n = len(arr)
        for i in range(n):
            swapped = False
            for j in range(n - 1 - i):
                if arr[j][0] > arr[j + 1][0]:
                    arr[j], arr[j + 1] = arr[j + 1], arr[j]
                    swapped = True
            if not swapped:
                break
        return arr
    if fn is insertion_sort:
        for i in range(1, len(arr)):
            key = arr[i]
            j = i - 1
            while j >= 0 and arr[j][0] > key[0]:
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = key
        return arr
    if fn is selection_sort:
        n = len(arr)
        for i in range(n):
            min_idx = i
            for j in range(i + 1, n):
                if arr[j][0] < arr[min_idx][0]:
                    min_idx = j
            if min_idx != i:
                arr[i], arr[min_idx] = arr[min_idx], arr[i]
        return arr
    raise ValueError(fn)


def _quick_sort_pairs(pairs: list[tuple[int, str]], rng: random.Random) -> list[tuple[int, str]]:
    arr = list(pairs)

    def _sort(lo: int, hi: int) -> None:
        stack = [(lo, hi)]
        while stack:
            lo, hi = stack.pop()
            if lo >= hi:
                continue
            pivot_idx = rng.randrange(lo, hi + 1)
            arr[lo], arr[pivot_idx] = arr[pivot_idx], arr[lo]
            pivot = arr[lo][0]
            i, j = lo + 1, hi
            while True:
                while i <= j and arr[i][0] < pivot:
                    i += 1
                while i <= j and arr[j][0] > pivot:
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


def stability_demo() -> None:
    """Показать, какие из четырёх сортировок стабильны.

    План: взять массив пар (ключ, метка) с повторяющимися ключами, например
    [(2, "a"), (1, "b"), (2, "c"), (1, "d")], отсортировать каждой сортировкой
    по ключу (сравнение только по p[0]!) и напечатать порядок меток при равных
    ключах. Вывод о стабильности каждой сортировки включить в отчёт.
    """
    pairs = [(2, "a"), (1, "b"), (2, "c"), (1, "d"), (2, "e")]
    print("\nДемонстрация стабильности (порядок меток при равных ключах):")
    print(f"  исходный: {pairs}")
    for fn, name in ((bubble_sort, "bubble_sort"),
                     (insertion_sort, "insertion_sort"),
                     (selection_sort, "selection_sort"),
                     (quick_sort, "quick_sort")):
        result = _sort_pairs_direct(fn, pairs)
        labels = [p[1] for p in result]
        print(f"  {name:16s} {labels}")
    print("  Стабильны: bubble_sort, insertion_sort (при строгом > сохраняют порядок равных).")
    print("  Нестабильны: selection_sort (обмен через минимум), quick_sort (перестановки).")


# ---------------------------------------------------------------------------
# 4. Классы входов (данные по варианту, детерминированно по seed)
# ---------------------------------------------------------------------------


def make_inputs(n: int, seed: int) -> dict[str, list[int]]:
    """Три класса входов размера n: упорядоченный, случайный, обратный."""
    rng = random.Random(seed + n)  # свой поток для каждого размера
    data = [rng.randint(-1_000_000, 1_000_000) for _ in range(n)]
    return {
        "упорядоченный": sorted(data),
        "случайный": data,
        "обратный": sorted(data, reverse=True),
    }


# ---------------------------------------------------------------------------
# 5. Верификация (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------

ALGORITHMS = {
    "bubble_sort": lambda a: bubble_sort(a)[0],
    "insertion_sort": lambda a: insertion_sort(a)[0],
    "selection_sort": lambda a: selection_sort(a)[0],
    "quick_sort": lambda a: quick_sort(a, random.Random(0)),
}


def is_sorted(a: list) -> bool:
    """Инвариант 1: неубывающий порядок элементов."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_algorithm(fn) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],                    # пустой массив
        [7],                   # один элемент
        [5, 5, 5, 5],          # все элементы равны
        [1, 2, 3, 4, 5],       # уже отсортирован
        [5, 4, 3, 2, 1],       # обратный порядок
    ]
    for a in boundary:
        res = fn(list(a))
        expect(isinstance(res, list), f"на {a} возвращён {type(res).__name__}, а не список")
        expect(is_sorted(res), f"нарушен порядок на {a}: получено {res}")
        expect(sorted(res) == sorted(a), f"не перестановка входа {a}: получено {res}")

    # Сверка с эталоном из стандартной библиотеки на сотнях случайных входов.
    rng = random.Random(0)
    for _ in range(300):
        a = [rng.randint(-100, 100) for _ in range(rng.randint(0, 80))]
        res = fn(list(a))
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_counters() -> None:
    """Счётчики: у сортировки выбором ровно n*(n-1)/2 сравнений на любом входе."""
    _, comparisons, _ = selection_sort([3, 1, 2, 5, 4])
    expect(comparisons == 10,
           f"selection_sort: неверный счётчик сравнений — {comparisons}, ожидалось 10")


def check_stability() -> None:
    """Собственная проверка стабильности: пузырёк и вставки стабильны."""
    pairs = [(2, "a"), (1, "b"), (2, "c"), (1, "d"), (2, "e")]
    for fn, name in ((bubble_sort, "bubble_sort"), (insertion_sort, "insertion_sort")):
        result = _sort_pairs_direct(fn, pairs)
        labels = [p[1] for p in result]
        expect(labels == ["b", "d", "a", "c", "e"],
               f"{name} должен быть стабильным, получено {labels}")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    # fn=fn фиксирует функцию текущего шага цикла (иначе все лямбды увидят последнюю)
    checks = [(name, lambda fn=fn: check_algorithm(fn)) for name, fn in ALGORITHMS.items()]
    checks.append(("счётчики", check_counters))
    checks.append(("стабильность", check_stability))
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
# 6. Бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES_QUADRATIC = [500, 1_000, 2_000, 4_000, 8_000]     # для простых сортировок
SIZES_QUICK = [1_000, 3_000, 10_000, 30_000, 100_000]   # для QuickSort
REPEATS = 5


def bench(fn, data: list) -> float:
    """Медиана времени выполнения fn(копия data) по REPEATS запускам, с прогревом."""
    fn(list(data))  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        arg = list(data)  # свежая копия: сортировка не должна получать свой результат
        t0 = time.perf_counter()
        fn(arg)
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
    """Замеры всех алгоритмов на трёх классах входов; результат — таблица и данные для графиков."""
    plans = [
        ("bubble_sort", ALGORITHMS["bubble_sort"], SIZES_QUADRATIC),
        ("insertion_sort", ALGORITHMS["insertion_sort"], SIZES_QUADRATIC),
        ("selection_sort", ALGORITHMS["selection_sort"], SIZES_QUADRATIC),
        ("quick_sort", lambda a: quick_sort(a, random.Random(seed)), SIZES_QUICK),
    ]
    results: dict = {}
    for name, fn, sizes in plans:
        print(f"\n{name}:")
        results[name] = {}
        for n in sizes:
            for cls, data in make_inputs(n, seed).items():
                t = bench(fn, data)
                results[name].setdefault(cls, []).append((n, t))
                print(f"  n={n:>7}  вход={cls:<13} t={t:.6f} c")

    print("\nНаклоны log-log по классам входов:")
    for name in ("bubble_sort", "insertion_sort", "selection_sort", "quick_sort"):
        for cls, points in results[name].items():
            print(f"  {name:16s} {cls:<13} наклон {log_log_slope(points):.2f}")
    return results


# ---------------------------------------------------------------------------
# 7. Графики
# ---------------------------------------------------------------------------


def plot_results(results: dict, out_dir: Path) -> None:
    """Log-log графики: отдельная панель на каждый алгоритм, кривые по классам входов."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены "
              "(pip install -r requirements.txt)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    order = ("bubble_sort", "insertion_sort", "selection_sort", "quick_sort")
    for ax, name in zip(axes.flat, order):
        for cls, points in results[name].items():
            ax.plot([n for n, _ in points], [t for _, t in points], marker="o",
                    label=f"{cls} (наклон ≈ {log_log_slope(points):.2f})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("размер входа n")
        ax.set_ylabel("время, с")
        ax.set_title(name)
        ax.grid(True, which="both", linewidth=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = out_dir / "lab03_sorts.png"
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
    stability_demo()
    results = run_benchmarks(seed)
    plot_results(results, args.out)


if __name__ == "__main__":
    main()