"""
guha.py — БОНУС: GUHA-анализ с расширенными логическими операторами.

Суть алгоритма:
  GUHA (General Unary Hypotheses Automaton) расширяет стандартные
  ассоциативные правила за счёт дополнительных логических операторов.

  Реализованные операторы:

  1. Implication (импликация): A → B
     Стандартное правило. Если пользователь смотрел A, то смотрел и B.
     Confidence = P(A∩B) / P(A)

  2. Equivalence (эквивалентность): A ↔ B
     Оба фильма всегда смотрят вместе — правило работает в обе стороны.
     Оба Conf(A→B) и Conf(B→A) должны превышать порог.

  3. Not_B (негация следствия): A → ¬B
     Если пользователь смотрел A, то B он НЕ смотрел (антагонисты).
     Confidence = P(A - B) / P(A)

  4. Double negation (двойная негация): ¬A → ¬B
     Если пользователь не смотрел A, то и B тоже не смотрел.
     Confidence = P(¬A ∩ ¬B) / P(¬A)

Запуск: python guha.py
"""

import pandas as pd
from collections import defaultdict

import time
import tracemalloc
from data_loader import (
    load_movielens_transactions,
    MIN_SUPPORT,
)

GUHA_MIN_CONFIDENCE = 0.5
TOP_N = 10


# ─────────────────────────────────────────────────────────────────────────────

def guha_analysis(freq_itemsets, transactions, n_trans,
                  min_confidence=GUHA_MIN_CONFIDENCE, top_n=TOP_N):
    """
    GUHA-анализ: генерирует правила с 4 логическими операторами.
    Работает на парах одноэлементных частых наборов.
    Возвращает словарь {оператор: [список правил]}.
    """
    item_tids = defaultdict(set)
    for tid, trans in enumerate(transactions):
        for item in trans:
            item_tids[item].add(tid)

    all_tids = set(range(n_trans))
    single_items = [list(k)[0] for k in freq_itemsets if len(k) == 1]
    pairs = [(a, b) for i, a in enumerate(single_items) for b in single_items[i+1:]]
    print(f"    Анализируем {len(pairs)} пар элементов...", flush=True)

    results = defaultdict(list)

    for idx, (A, B) in enumerate(pairs):
        if idx % 1000 == 0 and idx > 0:
            print(f"    ... {idx}/{len(pairs)}", flush=True)

        tids_A    = item_tids[A]
        tids_B    = item_tids[B]
        tids_notA = all_tids - tids_A
        tids_notB = all_tids - tids_B

        sup_A  = len(tids_A) / n_trans
        sup_B  = len(tids_B) / n_trans
        sup_AB = len(tids_A & tids_B) / n_trans

        if sup_A == 0 or sup_B == 0:
            continue

        # 1. Implication: A → B
        conf_AB = sup_AB / sup_A
        if conf_AB >= min_confidence:
            results['implication'].append({
                'rule':       f"{A}  →  {B}",
                'Support':    round(sup_AB,  4),
                'Confidence': round(conf_AB, 4),
                'Смысл':      'смотрит A → смотрит B',
            })

        # 2. Equivalence: A ↔ B
        conf_BA = sup_AB / sup_B
        if conf_AB >= min_confidence and conf_BA >= min_confidence:
            results['equivalence'].append({
                'rule':      f"{A}  ↔  {B}",
                'Support':   round(sup_AB,  4),
                'Conf(A→B)': round(conf_AB, 4),
                'Conf(B→A)': round(conf_BA, 4),
                'Смысл':     'смотрят всегда вместе',
            })

        # 3. Not_B: A → ¬B
        sup_A_notB = len(tids_A - tids_B) / n_trans
        conf_notB  = sup_A_notB / sup_A
        if conf_notB >= min_confidence:
            results['not_B'].append({
                'rule':       f"{A}  →  ¬{B}",
                'Support':    round(sup_A_notB, 4),
                'Confidence': round(conf_notB,  4),
                'Смысл':      'смотрит A → не смотрит B',
            })

        # 4. Double negation: ¬A → ¬B
        sup_notA      = len(tids_notA) / n_trans
        sup_notA_notB = len(tids_notA & tids_notB) / n_trans
        conf_neg      = sup_notA_notB / sup_notA if sup_notA > 0 else 0
        if conf_neg >= min_confidence:
            results['double_negation'].append({
                'rule':       f"¬{A}  →  ¬{B}",
                'Support':    round(sup_notA_notB, 4),
                'Confidence': round(conf_neg,      4),
                'Смысл':      'не смотрит A → не смотрит B',
            })

    # Сортируем по confidence, оставляем top_n
    for op in results:
        results[op] = sorted(
            results[op],
            key=lambda x: x.get('Confidence', x.get('Conf(A→B)', 0)),
            reverse=True
        )[:top_n]

    return dict(results)


def print_guha_results(guha_results):
    """Выводит результаты GUHA-анализа."""
    op_names = {
        'implication':    '1. Импликация (A → B)',
        'equivalence':    '2. Эквивалентность (A ↔ B)',
        'not_B':          '3. Негация следствия (A → ¬B)',
        'double_negation':'4. Двойная негация (¬A → ¬B)',
    }
    for op, label in op_names.items():
        rules = guha_results.get(op, [])
        print(f"\n  {label}  [{len(rules)} правил]")
        if not rules:
            print("    (правила не найдены при заданном пороге)")
            continue
        for r in rules:
            metrics = '  '.join(
                f"{k}={v}" for k, v in r.items()
                if k not in ('rule', 'Смысл')
            )
            print(f"    {r['rule']:<65}  {metrics}")
            print(f"         Смысл: {r['Смысл']}")


def save_guha_csv(guha_results, filename='rules_guha.csv'):
    """Сохраняет все GUHA-правила в CSV с унифицированными столбцами."""
    rows = []
    for operator, rules in guha_results.items():
        for r in rules:
            # Унифицируем: у equivalence два conf-столбца, приводим к одному
            conf_val = r.get('Confidence',
                        r.get('Conf(A->B)',
                          r.get('Conf(A→B)', '')))
            conf_b_val = r.get('Conf(B->A)',
                           r.get('Conf(B→A)', ''))
            rows.append({
                'Operator':   operator,
                'Rule':       r['rule'],
                'Support':    r.get('Support', ''),
                'Confidence': conf_val,
                'Conf(B→A)':  conf_b_val,  # заполнено только у equivalence
                'Meaning':    r.get('Смысл', ''),
            })
    if not rows:
        print("[!] Нет правил для сохранения.")
        return
    pd.DataFrame(rows).to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"[+] GUHA-правила сохранены: {filename}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("GUHA-АНАЛИЗ — расширенные логические операторы (MovieLens 100k)")
    print("=" * 70)
    print("""
Описание операторов:
  Implication    A → B    : стандартное ассоциативное правило
  Equivalence    A ↔ B    : оба направления работают (фильмы-пары)
  Not_B          A → ¬B   : аудитории не пересекаются (антагонисты)
  Double neg    ¬A → ¬B   : оба фильма игнорируются одними людьми
""")

    transactions = load_movielens_transactions()
    if not transactions:
        exit(1)

    n_trans = len(transactions)

    print("\n[1] Поиск частых 1-элементных наборов...")
    min_count = max(1, int(MIN_SUPPORT * n_trans))
    item_counts = defaultdict(int)
    for trans in transactions:
        for item in trans:
            item_counts[frozenset([item])] += 1
    freq_itemsets = {k: v for k, v in item_counts.items() if v >= min_count}
    print(f"    Частых 1-элементных наборов: {len(freq_itemsets)}")

    print(f"\n[2] GUHA-анализ (порог conf >= {GUHA_MIN_CONFIDENCE})...")
    tracemalloc.start()
    t0 = time.time()

    guha_results = guha_analysis(
        freq_itemsets, transactions, n_trans,
        min_confidence=GUHA_MIN_CONFIDENCE,
        top_n=TOP_N,
    )

    elapsed = time.time() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"    Время: {elapsed:.2f} с")
    print(f"    Пиковая память: {peak_mem / 1024 / 1024:.1f} МБ")

    print("\n[3] Результаты:")
    print_guha_results(guha_results)

    print("\n[4] Сохранение...")
    save_guha_csv(guha_results, 'rules_guha.csv')

    total = sum(len(v) for v in guha_results.values())
    print("\n" + "=" * 70)
    print(f"GUHA завершён. Правил: {total} | Время: {elapsed:.2f}с | Память: {peak_mem/1024/1024:.1f} МБ")
    print("=" * 70)