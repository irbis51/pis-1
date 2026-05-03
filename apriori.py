"""
apriori.py — алгоритм Apriori (максимально оптимизированная версия).

Оптимизации:
  - k=2: numpy матрица совстречаемости — в 50-100x быстрее наивного подхода
  - k=2: параллельное заполнение матрицы через multiprocessing (все ядра CPU)
  - k=3+: параллельный подсчёт поддержки кандидатов через multiprocessing
  - Транзакции кодируются в int для быстрых операций

Запуск: python apriori.py
"""

import time
import tracemalloc
import numpy as np
from collections import defaultdict
from multiprocessing import Pool, cpu_count

from data_loader import (
    load_movielens_transactions,
    generate_rules,
    print_top_rules,
    save_rules_csv,
    MIN_SUPPORT,
    MIN_CONFIDENCE,
)

# ─── Глобальные переменные для multiprocessing (передаются через fork) ────────
_trans_sets  = None
_id2item     = None
_id_to_pos   = None
_freq1_sorted = None


def _init_worker(trans_sets, id2item, id_to_pos, freq1_sorted):
    global _trans_sets, _id2item, _id_to_pos, _freq1_sorted
    _trans_sets   = trans_sets
    _id2item      = id2item
    _id_to_pos    = id_to_pos
    _freq1_sorted = freq1_sorted


def _fill_matrix_chunk(args):
    """Заполняет часть матрицы пар для chunk транзакций."""
    chunk, m = args
    local = np.zeros((m, m), dtype=np.int32)
    for ts in chunk:
        row = sorted(_id_to_pos[i] for i in ts if i in _id_to_pos)
        for a in range(len(row)):
            for b in range(a + 1, len(row)):
                local[row[a], row[b]] += 1
    return local


def _count_candidates_chunk(args):
    """Считает поддержку кандидатов для chunk транзакций."""
    chunk, cand_list = args
    local = defaultdict(int)
    for ts in chunk:
        ts_names = set(_id2item[i] for i in ts if i in _id2item)
        for cand in cand_list:
            if cand.issubset(ts_names):
                local[cand] += 1
    return dict(local)


# ─────────────────────────────────────────────────────────────────────────────

def apriori(transactions, min_support=MIN_SUPPORT):
    """
    Apriori с numpy + multiprocessing.

    Аргументы:
        transactions -- список списков строк (фильмов).
        min_support  -- минимальная относительная поддержка (0..1).

    Возвращает:
        Словарь {frozenset: count} всех частых наборов.
    """
    n = len(transactions)
    min_count = max(1, int(min_support * n))
    n_cpu = cpu_count()
    print(f"    Используется ядер CPU: {n_cpu}")

    # Шаг 0: кодируем строки в int
    all_items  = sorted({item for t in transactions for item in t})
    item2id    = {item: i for i, item in enumerate(all_items)}
    id2item    = {i: item for item, i in item2id.items()}
    trans_sets = [set(item2id[it] for it in t) for t in transactions]

    # Шаг 1: частые 1-элементные наборы
    counts1 = np.zeros(len(all_items), dtype=np.int32)
    for ts in trans_sets:
        for i in ts:
            counts1[i] += 1

    freq1_ids = set(np.where(counts1 >= min_count)[0].tolist())
    print(f"    k=1: частых наборов = {len(freq1_ids)}")

    all_freq = {frozenset([id2item[i]]): int(counts1[i]) for i in freq1_ids}
    if not freq1_ids:
        return all_freq

    freq1_sorted = sorted(freq1_ids)
    m = len(freq1_sorted)
    id_to_pos = {item_id: pos for pos, item_id in enumerate(freq1_sorted)}

    # Шаг 2: k=2 через numpy + параллельное заполнение матрицы
    print(f"    k=2: {m*(m-1)//2} пар, параллельный подсчёт ({n_cpu} ядер)...", flush=True)

    # Делим транзакции на чанки по числу ядер
    chunk_size = max(1, n // n_cpu)
    chunks = [trans_sets[i:i+chunk_size] for i in range(0, n, chunk_size)]

    with Pool(
        processes=n_cpu,
        initializer=_init_worker,
        initargs=(trans_sets, id2item, id_to_pos, freq1_sorted)
    ) as pool:
        matrices = pool.map(_fill_matrix_chunk, [(ch, m) for ch in chunks])

    # Суммируем локальные матрицы
    pair_counts = np.zeros((m, m), dtype=np.int32)
    for mat in matrices:
        pair_counts += mat

    rows, cols = np.where(pair_counts >= min_count)
    freq2 = {
        frozenset([id2item[freq1_sorted[r]], id2item[freq1_sorted[c]]]): int(pair_counts[r, c])
        for r, c in zip(rows.tolist(), cols.tolist())
    }
    all_freq.update(freq2)
    print(f"    k=2: частых = {len(freq2)}")

    # Шаг 3+: параллельный подсчёт поддержки кандидатов
    prev_L = list(freq2.keys())
    k = 3

    with Pool(
        processes=n_cpu,
        initializer=_init_worker,
        initargs=(trans_sets, id2item, id_to_pos, freq1_sorted)
    ) as pool:

        while prev_L:
            candidates = set()
            for i in range(len(prev_L)):
                for j in range(i + 1, len(prev_L)):
                    union = prev_L[i] | prev_L[j]
                    if len(union) != k:
                        continue
                    if all(union - {item} in all_freq for item in union):
                        candidates.add(union)

            print(f"    k={k}: кандидатов = {len(candidates)}", end='', flush=True)
            if not candidates:
                print()
                break

            cand_list = list(candidates)
            chunks_k  = [(ch, cand_list) for ch in chunks]
            results   = pool.map(_count_candidates_chunk, chunks_k)

            # Объединяем результаты от всех процессов
            cand_counts = defaultdict(int)
            for res in results:
                for k_, v in res.items():
                    cand_counts[k_] += v

            current  = {k_: v for k_, v in cand_counts.items() if v >= min_count}
            all_freq.update(current)
            prev_L   = list(current.keys())
            print(f"  ->  частых = {len(current)}")
            k += 1

    return all_freq


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ВАЖНО для Windows: без этого multiprocessing падает
    from multiprocessing import freeze_support
    freeze_support()

    print("=" * 70)
    print("АЛГОРИТМ APRIORI — поиск ассоциативных правил (MovieLens 100k)")
    print("=" * 70)

    transactions = load_movielens_transactions()
    if not transactions:
        exit(1)

    n_trans = len(transactions)
    print(f"\nПараметры: min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}")
    print(f"Доступно ядер CPU: {cpu_count()}")

    print("\n[1] Поиск частых наборов...")
    tracemalloc.start()
    t0 = time.time()

    freq_itemsets = apriori(transactions, MIN_SUPPORT)

    elapsed = time.time() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"\n    Всего частых наборов: {len(freq_itemsets)}")
    print(f"    Время: {elapsed:.2f} с")
    print(f"    Пиковая память: {peak_mem / 1024 / 1024:.1f} МБ")

    print("\n[2] Генерация правил...")
    rules = generate_rules(freq_itemsets, n_trans, MIN_CONFIDENCE)

    if rules:
        print_top_rules(rules, top_n=15, title="ТОП-15 ПРАВИЛ APRIORI (по SC):")
        save_rules_csv(rules, 'rules_apriori.csv')
    else:
        print("Правила не найдены. Уменьшите MIN_SUPPORT в data_loader.py")

    print("\n" + "=" * 70)
    print(f"Apriori завершён. Время: {elapsed:.2f}с | Память: {peak_mem/1024/1024:.1f} МБ")
    print("=" * 70)