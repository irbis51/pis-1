"""
data_loader.py — загрузка данных MovieLens 100k и генерация правил с метриками.
Импортируется всеми файлами алгоритмов и файлом сравнения.
"""

import requests
import zipfile
import io
import pandas as pd
from itertools import combinations
from collections import defaultdict


# ─── Настройки (меняй здесь для всех файлов сразу) ──────────────────────────
MIN_SUPPORT    = 0.15   # 10% пользователей минимум
MIN_CONFIDENCE = 0.3    # 30% достоверность минимум
# ─────────────────────────────────────────────────────────────────────────────


def load_movielens_transactions():
    """
    Загружает MovieLens 100k с сайта GroupLens.
    Каждый пользователь = транзакция: список фильмов с рейтингом >= 3.

    Возвращает: список списков строк (названий фильмов).
    """
    url = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
    print("[*] Загрузка MovieLens 100k...", flush=True)
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            ratings = pd.read_csv(
                z.open('ml-100k/u.data'), sep='\t', header=None,
                names=['user_id', 'item_id', 'rating', 'timestamp']
            )
            movies = pd.read_csv(
                z.open('ml-100k/u.item'), sep='|', encoding='latin-1',
                header=None, usecols=[0, 1], names=['item_id', 'title']
            )
    except Exception as e:
        print(f"[!] Ошибка загрузки: {e}")
        return None

    ratings = ratings[ratings['rating'] >= 3]
    df = ratings.merge(movies, on='item_id')
    transactions = df.groupby('user_id')['title'].apply(list).tolist()
    transactions = [list(set(t)) for t in transactions]

    n = len(transactions)
    unique = len({item for t in transactions for item in t})
    print(f"[+] Транзакций: {n}  |  Уникальных фильмов: {unique}")
    return transactions


def generate_rules(freq_itemsets, n_trans, min_confidence=MIN_CONFIDENCE):
    """
    Генерирует ассоциативные правила из словаря частых наборов.

    Метрики:
      Support    — доля транзакций, содержащих A и B: P(A∪B)
      Confidence — точность правила: P(A∪B)/P(A)
      Conviction — убеждённость: (1-S(B))/(1-Conf). >1 — зависимость реальна
      Lift       — улучшение vs случайного: Conf/S(B). >1 — положит. связь
      Leverage   — разность наблюд. и ожидаемой поддержки: S(AB)-S(A)*S(B)
      SC         — Support × Confidence, итоговая значимость

    Возвращает: список словарей с метриками.
    """
    rules = []
    multi = [k for k in freq_itemsets if len(k) >= 2]
    print(f"    Генерация правил из {len(multi)} наборов размера ≥2...", flush=True)

    for idx, itemset in enumerate(multi):
        if idx % 200 == 0 and idx > 0:
            print(f"    ... {idx}/{len(multi)}, правил: {len(rules)}", flush=True)
        sup_ab = freq_itemsets[itemset] / n_trans
        for size_ant in range(1, len(itemset)):
            for ant in combinations(itemset, size_ant):
                ant_set  = frozenset(ant)
                cons_set = itemset - ant_set
                if ant_set not in freq_itemsets or cons_set not in freq_itemsets:
                    continue
                sup_a = freq_itemsets[ant_set]  / n_trans
                sup_b = freq_itemsets[cons_set] / n_trans
                if sup_a == 0:
                    continue
                conf     = sup_ab / sup_a
                if conf < min_confidence:
                    continue
                lift     = conf / sup_b if sup_b > 0 else 0.0
                leverage = sup_ab - sup_a * sup_b
                conv     = (1 - sup_b) / (1 - conf) if conf < 1.0 else float('inf')
                sc       = sup_ab * conf
                rules.append({
                    'A':          set(ant_set),
                    'B':          set(cons_set),
                    'Support':    round(sup_ab,   4),
                    'Confidence': round(conf,      4),
                    'Conviction': round(conv, 4) if conv != float('inf') else float('inf'),
                    'Lift':       round(lift,      4),
                    'Leverage':   round(leverage,  4),
                    'SC':         round(sc,         4),
                })

    print(f"    Готово. Всего правил: {len(rules)}")
    return rules


def print_top_rules(rules, top_n=15, title="ТОП ПРАВИЛ (по SC)"):
    """Печатает таблицу топ-правил."""
    print(f"\n{title}")
    print(f"{'#':>3} {'Правило':<52} {'Sup':>6} {'Conf':>6} {'Lift':>6} {'Conv':>8} {'SC':>6}")
    print("-" * 90)
    for i, r in enumerate(sorted(rules, key=lambda x: x['SC'], reverse=True)[:top_n], 1):
        a_s = ', '.join(sorted(r['A'])[:2]) + ('...' if len(r['A']) > 2 else '')
        b_s = ', '.join(sorted(r['B'])[:2]) + ('...' if len(r['B']) > 2 else '')
        rule_s = f"{{{a_s}}} → {{{b_s}}}"
        conv_s = f"{r['Conviction']:.3f}" if r['Conviction'] != float('inf') else '∞'
        print(f"{i:>3} {rule_s:<52} {r['Support']:>6.4f} {r['Confidence']:>6.4f} "
              f"{r['Lift']:>6.3f} {conv_s:>8} {r['SC']:>6.4f}")


def save_rules_csv(rules, filename='rules.csv'):
    """Сохраняет правила в CSV."""
    import pandas as pd
    df = pd.DataFrame(rules)
    df['A'] = df['A'].apply(lambda x: ', '.join(sorted(x)))
    df['B'] = df['B'].apply(lambda x: ', '.join(sorted(x)))
    df['Conviction'] = df['Conviction'].replace(float('inf'), 999.0)
    import csv
    df.sort_values("SC", ascending=False).to_csv(filename, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)
    print(f"[+] Правила сохранены: {filename}")