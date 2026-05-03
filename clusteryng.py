"""
clustering.py — экспертная кластеризация на основе ассоциативных правил.

Суть:
  При достаточно высоких значениях Support и Confidence ассоциативные правила
  указывают на скрытые группы (кластеры) фильмов. Задача аналитика — осмыслить
  эти группы и дать им название (жанр, франшиза, тематика).

Методы:
  1. По жанровым ключевым словам в названии (эвристика)
  2. По принадлежности к франшизе
  3. По связности графа правил (graph clustering)

Запуск: python clustering.py
  Требует rules_apriori.csv / rules_fpgrowth.csv / rules_eclat.csv
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict


# ─── Жанровые ключевые слова (по конкретным названиям из MovieLens) ───────────
GENRE_KEYWORDS = {
    'Sci-Fi / Космос': [
        'star wars', 'empire strikes back', 'return of the jedi',
        'alien (1979)', 'aliens (1986)', 'blade runner', 'total recall',
        'back to the future', 'terminator', 'terminator 2',
        'independence day', 'contact (1997)', 'twelve monkeys',
        'men in black', '2001: a space odyssey', 'star trek',
        'e.t. the extra', 'fifth element', 'stargate',
    ],
    'Боевик': [
        'die hard', 'lethal weapon', 'true lies', 'speed (1994)',
        'under siege', 'broken arrow', 'top gun', 'commando',
        'rambo', 'first blood', 'cliffhanger', 'predator',
        'rock, the', 'con air', 'air force one',
        'mission: impossible', 'batman (1989)', 'batman forever',
    ],
    'Приключения': [
        'indiana jones', 'raiders of the lost ark', 'last crusade',
        'jurassic park', 'apollo 13', 'hunt for red october',
        'clear and present danger', 'patriot games',
        'national treasure', 'mummy', 'adventure',
        'braveheart', 'dances with wolves',
    ],
    'Драма': [
        'shawshank redemption', 'godfather', 'schindler',
        'forrest gump', 'good will hunting', 'rain man',
        'amadeus', 'dead poets society', 'one flew over',
        'gandhi', 'field of dreams', 'courage under fire',
        'in the line of fire', 'stand by me', 'dave (1993)',
        'mr. holland', 'philadelphia', 'quiz show',
        'american beauty', 'ordinary people',
    ],
    'Триллер/Криминал': [
        'silence of the lambs', 'fugitive, the', 'usual suspects',
        'seven (se7en)', 'se7en', 'pulp fiction', 'reservoir dogs',
        'goodfellas', 'scarface', 'fargo', 'taxi driver',
        'get shorty', 'raising arizona', 'time to kill',
        'primal fear', 'heat (1995)', 'ransom (1996)',
        'natural born', 'true romance', 'l.a. confidential',
    ],
    'Комедия': [
        'groundhog day', 'mrs. doubtfire', 'big lebowski',
        'monty python', 'holy grail', 'young frankenstein',
        'this is spinal tap', 'four weddings', 'fish called wanda',
        'blues brothers', 'home alone', 'ace ventura',
        'liar liar', 'nutty professor', 'jerry maguire',
        'when harry met sally', 'sleepless in seattle',
        'while you were sleeping', 'babe (1995)',
    ],
    'Мелодрама': [
        'titanic (1997)', 'pretty woman', 'ghost (1990)',
        'sense and sensibility', 'phenomenon (1996)',
        'sleepless in seattle', 'when harry met sally',
        'four weddings', 'bridges of madison',
        'message in a bottle', 'dirty dancing',
    ],
    'Анимация': [
        'toy story', 'lion king', 'aladdin (1992)',
        'beauty and the beast', 'little mermaid',
        'pocahontas', 'hunchback', 'bambi', 'dumbo',
        'jungle book', 'willy wonka', 'mary poppins',
        'snow white', 'cinderella', 'sleeping beauty',
        'pinocchio', 'fantasia',
    ],
    'Ужасы': [
        'nightmare on elm', 'exorcist', 'shining, the',
        'scream (1996)', 'halloween', "rosemary's baby",
        'carrie (1976)', 'silence of the lambs',
        'cape fear', 'misery (1990)',
    ],
    'Классика (до 1975)': [
        'casablanca', 'wizard of oz', 'citizen kane',
        'gone with the wind', 'vertigo', 'rear window',
        'psycho (1960)', 'jaws (1975)', 'clockwork orange',
        'graduate, the', 'butch cassidy', 'sting, the',
        'apocalypse now', 'sound of music',
        'to kill a mockingbird', "it's a wonderful life",
        'dr. strangelove', 'mr. smith goes',
        'singin\' in the rain', '12 angry men',
        'lawrence of arabia', 'bridge on the river kwai',
        'some like it hot', 'spartacus',
    ],
    'Спорт/Музыка': [
        'rocky (1976)', 'raging bull', 'field of dreams',
        'sting (1973)', 'babe (', 'jazz singer',
        'saturday night fever',
    ],
    'Документальный/Биография': [
        'schindler', 'gandhi', 'malcolm x',
        'chaplin (1992)', 'ed wood',
    ],
}

FRANCHISE_KEYWORDS = {
    'Звёздные войны':  ['star wars (1977)', 'empire strikes back', 'return of the jedi (1983)'],
    'Индиана Джонс':   ['raiders of the lost ark', 'indiana jones and the temple',
                        'indiana jones and the last crusade'],
    'Чужой':           ['alien (1979)', 'aliens (1986)', 'alien 3', 'alien resurrection'],
    'Терминатор':      ['terminator, the (1984)', 'terminator 2: judgment day'],
    'Назад в будущее': ['back to the future (1985)', 'back to the future part ii',
                        'back to the future part iii'],
    'Стар Трек':       ['star trek: the wrath of khan', 'star trek iii',
                        'star trek iv', 'star trek v', 'star trek vi',
                        'star trek: first contact', 'star trek: generations'],
    'Крёстный отец':   ['godfather, the (1972)', 'godfather: part ii'],
    'Смертельное оружие': ['lethal weapon', 'lethal weapon 2', 'lethal weapon 3'],
    'Крепкий орешек':  ['die hard (1988)', 'die hard 2', 'die hard with a vengeance'],
}


# ─────────────────────────────────────────────────────────────────────────────

def guess_genre(title):
    t = title.lower()
    for genre, keywords in GENRE_KEYWORDS.items():
        if any(kw in t for kw in keywords):
            return genre
    return 'Другое'


def guess_franchise(title):
    t = title.lower()
    for franchise, keywords in FRANCHISE_KEYWORDS.items():
        if any(kw in t for kw in keywords):
            return franchise
    return None


def load_rules(filename=None):
    candidates = ['rules_apriori.csv', 'rules_fpgrowth.csv', 'rules_eclat.csv']
    if filename:
        candidates = [filename] + candidates
    for fn in candidates:
        if os.path.exists(fn):
            print(f"[+] Загружаем правила из: {fn}")
            df = pd.read_csv(fn)
            # Принудительная конвертация числовых столбцов
            for col in ['Lift', 'Confidence', 'Support', 'Leverage', 'SC', 'Conviction']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            print(f"    Правил: {len(df)}")
            print(f"    Lift: min={df['Lift'].min():.2f}, max={df['Lift'].max():.2f}, mean={df['Lift'].mean():.2f}")
            return df
    print("[!] Не найден ни один файл с правилами.")
    print("    Запустите сначала: python apriori.py")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Метод 1: по жанрам
# ─────────────────────────────────────────────────────────────────────────────

def cluster_by_genre(rules_df):
    movies = set()
    for _, row in rules_df.iterrows():
        movies.update(str(row['A']).split(', '))
        movies.update(str(row['B']).split(', '))

    clusters = defaultdict(set)
    for movie in movies:
        clusters[guess_genre(movie)].add(movie)
    return dict(clusters)


# ─────────────────────────────────────────────────────────────────────────────
# Метод 2: по франшизам
# ─────────────────────────────────────────────────────────────────────────────

def cluster_by_franchise(rules_df):
    movies = set()
    for _, row in rules_df.iterrows():
        movies.update(str(row['A']).split(', '))
        movies.update(str(row['B']).split(', '))

    clusters = defaultdict(set)
    for movie in movies:
        fr = guess_franchise(movie)
        if fr:
            clusters[fr].add(movie)
    return dict(clusters)


# ─────────────────────────────────────────────────────────────────────────────
# Метод 3: по графу правил
# Автоматически подбираем порог Lift чтобы получить 5-15 кластеров
# ─────────────────────────────────────────────────────────────────────────────

def cluster_by_graph(rules_df):
    """
    Строит взвешенный граф правил и применяет алгоритм
    Greedy Modularity Communities для выявления сообществ.

    Метод community detection лучше подходит для данных где
    все фильмы сильно связаны — он находит группы с максимальной
    внутренней связностью и минимальной внешней.

    Вес ребра = сумма Lift всех правил между двумя фильмами.
    """
    from networkx.algorithms import community as nx_community

    LIFT_THRESH = 2.0
    CONF_THRESH = 0.50

    G = nx.Graph()
    filtered = rules_df[
        (rules_df['Lift'] >= LIFT_THRESH) &
        (rules_df['Confidence'] >= CONF_THRESH)
    ]
    print(f"    Правил для графа (Lift>={LIFT_THRESH}, Conf>={CONF_THRESH}): {len(filtered)}")

    for _, row in filtered.iterrows():
        a_films = [x.strip() for x in str(row['A']).split(', ') if x.strip()]
        b_films = [x.strip() for x in str(row['B']).split(', ') if x.strip()]
        lift = float(row['Lift'])
        for a in a_films:
            for b in b_films:
                if G.has_edge(a, b):
                    G[a][b]['weight'] += lift
                else:
                    G.add_edge(a, b, weight=lift)

    print(f"    Узлов: {G.number_of_nodes()}, рёбер: {G.number_of_edges()}")

    # Community detection — находит сообщества с максимальной модулярностью
    communities = list(nx_community.greedy_modularity_communities(G, weight='weight'))
    communities.sort(key=len, reverse=True)
    print(f"    Сообществ найдено: {len(communities)}")

    clusters = {}
    for i, component in enumerate(communities, 1):
        # Определяем доминирующий жанр кластера
        genre_votes = defaultdict(int)
        for movie in component:
            genre_votes[guess_genre(movie)] += 1
        top_genre = max(genre_votes, key=genre_votes.get)
        label = f'Кластер {i}: {top_genre} ({len(component)} фильмов)'
        clusters[label] = component

    return clusters, G, LIFT_THRESH, CONF_THRESH


# ─────────────────────────────────────────────────────────────────────────────
# Визуализация
# ─────────────────────────────────────────────────────────────────────────────

def plot_genre_distribution(genre_clusters):
    labels, sizes = [], []
    for genre, movies in sorted(genre_clusters.items(), key=lambda x: -len(x[1])):
        if len(movies) > 0:
            labels.append(f"{genre} ({len(movies)})")
            sizes.append(len(movies))

    fig, ax = plt.subplots(figsize=(12, 9))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct='%1.1f%%',
        startangle=140, pctdistance=0.82,
        colors=plt.cm.Set3(np.linspace(0, 1, len(sizes)))
    )
    for text in texts:
        text.set_fontsize(8)
    for at in autotexts:
        at.set_fontsize(8)
    ax.set_title('Распределение фильмов по жанровым кластерам', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('clustering_genres_pie.png', dpi=100)
    plt.show()
    print("[+] Сохранено: clustering_genres_pie.png")


def plot_graph_clusters(G, graph_clusters, lift_thresh, conf_thresh):
    if not G.edges():
        print("    Нет рёбер для визуализации.")
        return

    # Топ-5 кластеров по размеру
    top_clusters = dict(list(graph_clusters.items())[:5])
    top_nodes    = set()
    for nodes in top_clusters.values():
        top_nodes.update(nodes)

    subG = G.subgraph(top_nodes)
    cmap = plt.cm.Set2(np.linspace(0, 1, len(top_clusters)))

    color_map = {}
    for i, (label, nodes) in enumerate(top_clusters.items()):
        for node in nodes:
            color_map[node] = cmap[i]

    node_colors = [color_map.get(n, [0.8, 0.8, 0.8, 1.0]) for n in subG.nodes()]

    # Размер узла пропорционален степени
    degrees    = dict(subG.degree())
    node_sizes = [300 + degrees.get(n, 1) * 80 for n in subG.nodes()]

    plt.figure(figsize=(18, 12))
    pos = nx.spring_layout(subG, seed=42, k=2.0)
    nx.draw(subG, pos,
            with_labels=True,
            node_color=node_colors,
            node_size=node_sizes,
            font_size=6,
            edge_color='#AAAAAA',
            width=0.8,
            alpha=0.9)

    from matplotlib.patches import Patch
    legend = [Patch(color=cmap[i], label=label)
              for i, label in enumerate(list(top_clusters.keys())[:5])]
    plt.legend(handles=legend, loc='upper left', fontsize=8)
    plt.title(f'Граф кластеров (топ-5, Lift>={lift_thresh}, Conf>={conf_thresh})', fontsize=13)
    plt.tight_layout()
    plt.savefig('clustering_graph.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("[+] Сохранено: clustering_graph.png")


def plot_franchise_bars(franchise_clusters):
    if not franchise_clusters:
        print("    Франшизы не найдены.")
        return

    names  = list(franchise_clusters.keys())
    counts = [len(v) for v in franchise_clusters.values()]
    # Сортируем по убыванию
    pairs  = sorted(zip(counts, names), reverse=True)
    counts = [p[0] for p in pairs]
    names  = [p[1] for p in pairs]

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.6)))
    bars = ax.barh(names, counts, color='#AED6F1', edgecolor='black')
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                str(cnt), va='center', fontsize=10)
    ax.set_xlabel('Количество фильмов в правилах')
    ax.set_title('Франшизы в ассоциативных правилах', fontsize=13)
    plt.tight_layout()
    plt.savefig('clustering_franchises.png', dpi=100)
    plt.show()
    print("[+] Сохранено: clustering_franchises.png")


def save_clusters_csv(genre_clusters, franchise_clusters, graph_clusters):
    rows = []
    for genre, movies in genre_clusters.items():
        for movie in sorted(movies):
            rows.append({
                'Метод':    'Жанр',
                'Кластер':  genre,
                'Фильм':    movie,
                'Франшиза': guess_franchise(movie) or '',
            })
    for label, movies in graph_clusters.items():
        for movie in sorted(movies):
            rows.append({
                'Метод':    'Граф',
                'Кластер':  label,
                'Фильм':    movie,
                'Франшиза': guess_franchise(movie) or '',
            })
    pd.DataFrame(rows).to_csv('clusters.csv', index=False, encoding='utf-8-sig')
    print("[+] Кластеры сохранены: clusters.csv")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("ЭКСПЕРТНАЯ КЛАСТЕРИЗАЦИЯ НА ОСНОВЕ АССОЦИАТИВНЫХ ПРАВИЛ")
    print("=" * 70)

    rules_df = load_rules()
    if rules_df is None:
        exit(1)

    # ── Метод 1: по жанрам ────────────────────────────────────────────────────
    print("\n[1] КЛАСТЕРИЗАЦИЯ ПО ЖАНРАМ:")
    genre_clusters = cluster_by_genre(rules_df)
    total = sum(len(v) for v in genre_clusters.values())
    for genre, movies in sorted(genre_clusters.items(), key=lambda x: -len(x[1])):
        sample = ', '.join(sorted(movies)[:4])
        more   = f' ... и ещё {len(movies)-4}' if len(movies) > 4 else ''
        pct    = 100 * len(movies) / total if total > 0 else 0
        print(f"  [{genre:<25}] {len(movies):3d} ({pct:4.1f}%): {sample}{more}")

    # ── Метод 2: по франшизам ─────────────────────────────────────────────────
    print("\n[2] КЛАСТЕРИЗАЦИЯ ПО ФРАНШИЗАМ:")
    franchise_clusters = cluster_by_franchise(rules_df)
    if franchise_clusters:
        for fr, movies in sorted(franchise_clusters.items(), key=lambda x: -len(x[1])):
            print(f"  [{fr:<25}] {len(movies):2d} фильмов: {', '.join(sorted(movies))}")
    else:
        print("  Франшизы не найдены.")

    # ── Метод 3: по графу ─────────────────────────────────────────────────────
    print("\n[3] КЛАСТЕРИЗАЦИЯ ПО ГРАФУ (автоподбор порога):")
    graph_clusters, G, lift_t, conf_t = cluster_by_graph(rules_df)
    for label, movies in list(graph_clusters.items())[:10]:
        sample = ', '.join(sorted(movies)[:4])
        more   = f' ... и ещё {len(movies)-4}' if len(movies) > 4 else ''
        print(f"  {label}: {sample}{more}")

    print("""
ИНТЕРПРЕТАЦИЯ:
  Жанровые кластеры — фильмы одного жанра которые смотрят вместе.
  Франшизные кластеры — части одной серии, аудитория почти полностью совпадает.
  Граф-кластеры — объективные группы без ручной разметки, только на основе
  силы связей (Lift и Confidence). Узлы в центре графа — "хабы",
  фильмы которые смотрят вместе с очень многими другими.
""")

    print("[4] ВИЗУАЛИЗАЦИЯ:")
    plot_genre_distribution(genre_clusters)
    plot_franchise_bars(franchise_clusters)
    plot_graph_clusters(G, graph_clusters, lift_t, conf_t)

    print("\n[5] СОХРАНЕНИЕ:")
    save_clusters_csv(genre_clusters, franchise_clusters, graph_clusters)

    print("\n" + "=" * 70)
    print("Кластеризация завершена.")
    print("=" * 70)