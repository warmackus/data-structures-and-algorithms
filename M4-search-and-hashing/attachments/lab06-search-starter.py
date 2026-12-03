#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 6. Линейный, бинарный и интерполяционный поиск — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-06 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Каждая функция поиска работает с отсортированным по неубыванию массивом
и возвращает пару (индекс найденного элемента или -1, число сравнений ключей).

Запуск: python lab06-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import bisect
import math
import random
import statistics
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска (реализуются вручную, без in/index/bisect в основной части)
# ---------------------------------------------------------------------------


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Линейный поиск первого вхождения key.

    Возвращает (индекс первого вхождения или -1, число сравнений ключей).
    Сложность: O(n) в худшем, O(1) в лучшем.
    """
    for i, value in enumerate(a):
        if value == key:
            return i, i + 1
        if value > key:  # массив отсортирован — дальше искать бессмысленно
            return -1, i + 1
    return -1, len(a)


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Бинарный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Инвариант: искомый элемент, если он есть, лежит в [lo, hi].
    Сложность: O(log n) в худшем, O(1) в лучшем.
    """
    lo, hi = 0, len(a) - 1
    comparisons = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Интерполяционный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Позиция зонда: mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo]).
    Средняя сложность на равномерных данных: O(log log n), худший случай O(n).
    """
    lo, hi = 0, len(a) - 1
    comparisons = 0
    while lo <= hi:
        comparisons += 1
        if key < a[lo] or key > a[hi]:
            return -1, comparisons
        if a[hi] == a[lo]:
            # все элементы на отрезке равны — либо key == a[lo], либо не найдём
            return (lo, comparisons) if a[lo] == key else (-1, comparisons)
        mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo])
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


# ---------------------------------------------------------------------------
# 2. Данные по варианту: два распределения, присутствующие/отсутствующие ключи
# ---------------------------------------------------------------------------


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Отсортированный массив n ключей: 'uniform' — равномерное распределение,
    'exponential' — неравномерное (экспоненциальное, значения сгущаются у нуля)."""
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"неизвестное распределение: {distribution!r}")


def pick_keys(a: list[int], rng: random.Random, count: int,
              present: bool) -> list[int]:
    """count ключей для серии поисков: присутствующие берутся из массива,
    отсутствующие подбираются вне множества его значений."""
    if present:
        return [a[rng.randrange(len(a))] for _ in range(count)]
    have = set(a)
    hi = (a[-1] if a else 0) + 2
    keys: list[int] = []
    while len(keys) < count:
        k = rng.randint(-hi, hi)
        if k not in have:
            keys.append(k)
    return keys


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------

ALGORITHMS = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_boundary() -> None:
    """Граничные случаи для всех трёх алгоритмов."""
    for name, fn in ALGORITHMS:
        expect(fn([], 1) == (-1, 0), f"{name}: пустой массив")
        expect(fn([7], 7)[0] == 0, f"{name}: один элемент, ключ найден")
        expect(fn([7], 3)[0] == -1, f"{name}: один элемент, ключ отсутствует")
        a = [1, 3, 3, 5, 8, 13, 21]
        expect(fn(a, 1)[0] == 0, f"{name}: первый элемент")
        expect(fn(a, 21)[0] == len(a) - 1, f"{name}: последний элемент")
        expect(fn(a, 4)[0] == -1, f"{name}: отсутствующий ключ внутри диапазона")
        expect(fn(a, 100)[0] == -1, f"{name}: ключ вне диапазона")
        # все элементы равны
        expect(fn([5, 5, 5, 5], 5)[0] != -1, f"{name}: все равны, ключ есть")
        expect(fn([5, 5, 5, 5], 3)[0] == -1, f"{name}: все равны, ключа нет")


def check_against_reference() -> None:
    """Сверка с эталоном стандартной библиотеки на случайных массивах."""
    rng = random.Random(0)
    for _ in range(300):
        a = sorted(rng.randint(0, 60) for _ in range(rng.randint(1, 40)))
        key = rng.randint(-5, 65)
        # Эталон присутствия ключа — bisect_left (и, эквивалентно, оператор in).
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        expect(present == (key in a), "эталон bisect и in разошлись")
        for name, fn in ALGORITHMS:
            idx, cmp_count = fn(a, key)
            expect(cmp_count >= 1, f"{name}: счётчик сравнений не ведётся")
            if present:
                # При дубликатах бинарный/интерполяционный могут вернуть
                # любое вхождение — проверяем значение по индексу.
                expect(idx != -1 and a[idx] == key, f"{name}: ключ не найден")
            else:
                expect(idx == -1, f"{name}: найден отсутствующий ключ")
        # Линейный поиск обязан возвращать первое вхождение — эталон list.index.
        if present:
            expect(linear_search(a, key)[0] == a.index(key),
                   f"linear_search: не первое вхождение для {key} в {a}")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = (("граничные случаи", check_boundary),
              ("сверка с эталоном", check_against_reference))
    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:  # noqa: BLE001
            import traceback
            print(f"  {name}: ИСКЛЮЧЕНИЕ")
            traceback.print_exc()
            failed += 1
        else:
            print(f"  {name}: OK")
    if failed:
        raise SystemExit(f"self_check: не пройдено разделов — {failed}; "
                         f"замеры выполняются только после всех проверок.")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Бенчмарк: сравнения и время от n (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5      # число повторов серии замеров (берётся медиана)
N_KEYS = 200     # число ключей в одной серии поисков


def bench(fn, a: list[int], keys: list[int]) -> float:
    """Медиана времени одной серии поисков по REPEATS запускам, с прогревом."""
    for k in keys:  # прогрев — не учитывается
        fn(a, k)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for k in keys:
            fn(a, k)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def mean_comparisons(fn, a: list[int], keys: list[int]) -> float:
    """Среднее число сравнений ключей на один поиск."""
    return statistics.mean(fn(a, k)[1] for k in keys)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Наклон прямой в осях (log n, log t)."""
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / sum((x - mx) ** 2 for x in xs))


def run_benchmarks(seed: int) -> dict:
    rng = random.Random(seed)
    results: dict = {}
    for distribution in ("uniform", "exponential"):
        print(f"\nРаспределение: {distribution}")
        results[distribution] = {}
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                label = "есть" if present else "нет"
                for name, fn in ALGORITHMS:
                    if name == "linear" and n > 30_000:
                        continue  # линейный поиск: большие n занимают минуты
                    cmps = mean_comparisons(fn, a, keys)
                    t = bench(fn, a, keys)
                    key = (name, label)
                    results[distribution].setdefault(key, []).append((n, cmps, t))
                    print(f"  n={n:>7}  ключ {label:<4}  {name:<13}"
                          f"  сравнений={cmps:>10.1f}  t={t:.6f} c")

    print("\nНаклоны log-log (время, по ключам «есть»):")
    for distribution, by_key in results.items():
        for (name, label), points in by_key.items():
            if label != "есть":
                continue
            t_points = [(n, t) for n, _, t in points]
            print(f"  {distribution:12s} {name:14s} наклон {log_log_slope(t_points):.2f}")
    return results


# ---------------------------------------------------------------------------
# 5. Графики
# ---------------------------------------------------------------------------


def plot_results(results: dict, out_dir: Path) -> None:
    """4 панели: сравнения/время × uniform/exponential."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены "
              "(pip install -r requirements.txt)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for col, distribution in enumerate(("uniform", "exponential")):
        ax_cmp = axes[0][col]
        ax_time = axes[1][col]
        for (name, label), points in results[distribution].items():
            if label != "есть":
                continue
            ns = [n for n, _, _ in points]
            ax_cmp.plot(ns, [c for _, c, _ in points], marker="o", label=name)
            ax_time.plot(ns, [t for _, _, t in points], marker="o", label=name)
        ax_cmp.set_xscale("log")
        ax_cmp.set_yscale("log")
        ax_cmp.set_xlabel("n")
        ax_cmp.set_ylabel("среднее число сравнений")
        ax_cmp.set_title(f"{distribution}: сравнения (ключ есть)")
        ax_cmp.grid(True, which="both", linewidth=0.3)
        ax_cmp.legend()
        ax_time.set_xscale("log")
        ax_time.set_yscale("log")
        ax_time.set_xlabel("n")
        ax_time.set_ylabel("время серии, с")
        ax_time.set_title(f"{distribution}: время (ключ есть)")
        ax_time.grid(True, which="both", linewidth=0.3)
        ax_time.legend()
    fig.tight_layout()
    out_path = out_dir / "lab06_search.png"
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