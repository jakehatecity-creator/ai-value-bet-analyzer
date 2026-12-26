import os
import json
import csv
import time
import hashlib
from io import StringIO
from datetime import datetime
import pandas as pd
import numpy as np
from scipy.stats import poisson
import requests
import streamlit as st

st.set_page_config(page_title="AI Value Bet Analyzer", page_icon="⚽", layout="wide")

CURRENT_SEASON = "2627"
PREV_SEASON = "2526"

LEAGUES = {
    "Англия – Висша лига": ("E0", "soccer_epl"),
    "Испания – Ла Лига": ("SP1", "soccer_spain_la_liga"),
    "Италия – Серия А": ("I1", "soccer_italy_serie_a"),
    "Германия – Бундеслига": ("D1", "soccer_germany_bundesliga"),
    "Франция – Лига 1": ("F1", "soccer_france_ligue_one"),
    "Нидерландия – Ередивизи": ("N1", "soccer_netherlands_eredivisie"),
    "Португалия – Примейра Лига": ("P1", "soccer_portugal_primeira_liga"),
}

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-helium",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]
API_FOOTBALL_LEAGUES = {
    "E0": 39,    # Англия – Висша лига
    "SP1": 140,  # Испания – Ла Лига
    "I1": 135,   # Италия – Серия А
    "D1": 78,    # Германия – Бундеслига
    "F1": 61,    # Франция – Лига 1
    "N1": 88,    # Нидерландия – Ередивизи
    "P1": 94,    # Португалия – Примейра Лига
}
API_FOOTBALL_SEASON = 2026

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "data_cache")
LOG_FILE = os.path.join(BASE_DIR, "predictions_log.csv")
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")


def load_keys() -> dict:
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_keys(odds_key: str, gemini_key: str, api_football_key: str = ""):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "odds_api_key": odds_key,
            "gemini_api_key": gemini_key,
            "api_football_key": api_football_key,
        }, f)


def load_single_season(code: str, season: str, force_update: bool = False) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    local_path = os.path.join(CACHE_DIR, f"{code}_{season}.csv")
    url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"

    if force_update or not os.path.exists(local_path):
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        df.to_csv(local_path, index=False)
    else:
        df = pd.read_csv(local_path)

    base_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
    optional_cols = ['HTHG', 'HTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HY', 'AY']
    keep_cols = base_cols + [c for c in optional_cols if c in df.columns]
    df = df[keep_cols].dropna(subset=base_cols).copy()
    df['FTHG'] = df['FTHG'].astype(int)
    df['FTAG'] = df['FTAG'].astype(int)
    df['Season'] = season
    return df


def get_league_data(code: str, include_prev: bool = True, force_update: bool = False):
    curr_df = load_single_season(code, CURRENT_SEASON, force_update=force_update)
    if include_prev:
        try:
            prev_df = load_single_season(code, PREV_SEASON, force_update=False)
            full_df = pd.concat([prev_df, curr_df], ignore_index=True)
        except Exception:
            full_df = curr_df.copy()
    else:
        full_df = curr_df.copy()
    return curr_df, full_df


def get_team_recent_form(df: pd.DataFrame, team: str, n: int = 5) -> dict:
    games = df[(df['HomeTeam'] == team) | (df['AwayTeam'] == team)].tail(n)
    pts, gf, ga = 0, 0, 0
    results = []
    for _, row in games.iterrows():
        is_home = row['HomeTeam'] == team
        scored = row['FTHG'] if is_home else row['FTAG']
        conceded = row['FTAG'] if is_home else row['FTHG']
        gf += scored
        ga += conceded
        if scored > conceded:
            pts += 3
            results.append("W")
        elif scored == conceded:
            pts += 1
            results.append("D")
        else:
            results.append("L")
    return {
        "games": len(games),
        "points": pts,
        "form": " ".join(results),
        "gf_avg": gf / len(games) if len(games) > 0 else 0,
        "ga_avg": ga / len(games) if len(games) > 0 else 0,
    }


def format_form_badges(form_str: str) -> str:
    mapping = {"W": "🟩", "D": "⬜", "L": "🟥"}
    return " ".join(mapping.get(x, x) for x in form_str.split())


def market_hit(row, team: str, market: str):
    """Връща True/False дали даден пазар е излязъл в конкретния мач за отбора."""
    is_home = row['HomeTeam'] == team
    fthg, ftag = row['FTHG'], row['FTAG']
    total_goals = fthg + ftag
    gf = fthg if is_home else ftag
    ga = ftag if is_home else fthg

    if market == '1 (Домакин)':
        return gf > ga
    elif market == 'X (Равен)':
        return gf == ga
    elif market == '2 (Гост)':
        return gf < ga
    elif market == '1X (Двоен шанс)':
        return gf >= ga
    elif market == 'X2 (Двоен шанс)':
        return gf <= ga
    elif market == '12 (Двоен шанс)':
        return gf != ga
    elif market == '1 DNB (Равенство няма залог)':
        return None if gf == ga else (gf > ga)
    elif market == '2 DNB (Равенство няма залог)':
        return None if gf == ga else (gf < ga)
    elif market == 'Домакин -1.5 AH':
        return (gf - ga) >= 2
    elif market == 'Гост +1.5 AH':
        return (ga - gf) <= 1
    elif market == 'Гост -1.5 AH':
        return (ga - gf) >= 2
    elif market == 'Домакин +1.5 AH':
        return (gf - ga) <= 1
    elif market.startswith('Над ') and market.endswith(' гола'):
        return total_goals > float(market.split()[1])
    elif market.startswith('Под ') and market.endswith(' гола'):
        return total_goals < float(market.split()[1])
    elif market == 'BTTS - Да':
        return (fthg > 0) and (ftag > 0)
    elif market == 'BTTS - Не':
        return (fthg == 0) or (ftag == 0)
    elif market == 'BTTS Да & Над 2.5':
        return (fthg > 0) and (ftag > 0) and (total_goals > 2.5)
    elif market == '1 & Над 2.5':
        return (gf > ga) and (total_goals > 2.5)
    elif market == '2 & Над 2.5':
        return (gf < ga) and (total_goals > 2.5)
    elif market == '1 & Под 3.5':
        return (gf > ga) and (total_goals < 3.5)
    elif market == '2 & Под 3.5':
        return (gf < ga) and (total_goals < 3.5)
    elif market.startswith('Домакин Над ') and ' гола' in market:
        return gf > float(market.split()[2])
    elif market.startswith('Домакин Под ') and ' гола' in market:
        return gf < float(market.split()[2])
    elif market.startswith('Гост Над ') and ' гола' in market:
        return gf > float(market.split()[2])
    elif market.startswith('Гост Под ') and ' гола' in market:
        return gf < float(market.split()[2])
    elif market == 'Домакин суха мрежа':
        return ga == 0
    elif market == 'Гост суха мрежа':
        return ga == 0
    elif market.startswith('HT '):
        if 'HTHG' not in row or 'HTAG' not in row or pd.isna(row['HTHG']) or pd.isna(row['HTAG']):
            return None
        ht_gf = row['HTHG'] if is_home else row['HTAG']
        ht_ga = row['HTAG'] if is_home else row['HTHG']
        ht_tot = row['HTHG'] + row['HTAG']
        if market == 'HT 1 (Домакин)':
            return ht_gf > ht_ga
        elif market == 'HT X (Равен)':
            return ht_gf == ht_ga
        elif market == 'HT 2 (Гост)':
            return ht_gf < ht_ga
        elif market == 'HT Над 0.5 гола':
            return ht_tot > 0.5
        elif market == 'HT Под 0.5 гола':
            return ht_tot < 0.5
        elif market == 'HT Над 1.5 гола':
            return ht_tot > 1.5
        elif market == 'HT Под 1.5 гола':
            return ht_tot < 1.5
        elif market == 'HT BTTS - Да':
            return (row['HTHG'] > 0) and (row['HTAG'] > 0)
    elif market.startswith('Ъгли '):
        if 'HC' not in row or 'AC' not in row or pd.isna(row['HC']) or pd.isna(row['AC']):
            return None
        total_c = row['HC'] + row['AC']
        line = float(market.split()[-1])
        return total_c > line if 'Над' in market else total_c < line
    elif market.startswith('Картони '):
        if 'HY' not in row or 'AY' not in row or pd.isna(row['HY']) or pd.isna(row['AY']):
            return None
        total_y = row['HY'] + row['AY']
        line = float(market.split()[-1])
        return total_y > line if 'Над' in market else total_y < line
    return None


def calc_hit_rate(df: pd.DataFrame, team: str, market: str, n: int, venue_only: bool = False, as_home: bool = True) -> str:
    if venue_only:
        games = df[df['HomeTeam'] == team] if as_home else df[df['AwayTeam'] == team]
    else:
        games = df[(df['HomeTeam'] == team) | (df['AwayTeam'] == team)]
    games = games.tail(n)
    if len(games) == 0:
        return "-"
    hits, total = 0, 0
    for _, row in games.iterrows():
        res = market_hit(row, team, market)
        if res is not None:
            total += 1
            if res:
                hits += 1
    if total == 0:
        return "-"
    return f"{hits}/{total} ({hits / total * 100:.0f}%)"


def calculate_strengths(df: pd.DataFrame):
    avg_home = df['FTHG'].mean()
    avg_away = df['FTAG'].mean()
    has_ht = 'HTHG' in df.columns and 'HTAG' in df.columns
    has_corners = 'HC' in df.columns and 'AC' in df.columns
    has_cards = 'HY' in df.columns and 'AY' in df.columns
    has_shots = 'HS' in df.columns and 'AS' in df.columns and 'HST' in df.columns and 'AST' in df.columns

    avg_hthg = df['HTHG'].dropna().mean() if has_ht else 0
    avg_htag = df['HTAG'].dropna().mean() if has_ht else 0
    avg_hc = df['HC'].dropna().mean() if has_corners else 0
    avg_ac = df['AC'].dropna().mean() if has_corners else 0
    avg_hy = df['HY'].dropna().mean() if has_cards else 0
    avg_ay = df['AY'].dropna().mean() if has_cards else 0
    avg_hs = df['HS'].dropna().mean() if has_shots else 0
    avg_as = df['AS'].dropna().mean() if has_shots else 0
    avg_hst = df['HST'].dropna().mean() if has_shots else 0
    avg_ast = df['AST'].dropna().mean() if has_shots else 0
    has_shots = all(c in df.columns for c in ['HS', 'AS', 'HST', 'AST'])
    avg_hs = df['HS'].dropna().mean() if has_shots else 0
    avg_as = df['AS'].dropna().mean() if has_shots else 0
    avg_hst = df['HST'].dropna().mean() if has_shots else 0
    avg_ast = df['AST'].dropna().mean() if has_shots else 0
    teams = sorted(set(df['HomeTeam']).union(set(df['AwayTeam'])))
    strengths = {}

    for team in teams:
        h = df[df['HomeTeam'] == team]
        a = df[df['AwayTeam'] == team]
        entry = {
            'home_attack': (h['FTHG'].mean() / avg_home) if len(h) > 0 else 1.0,
            'home_defense': (h['FTAG'].mean() / avg_away) if len(h) > 0 else 1.0,
            'away_attack': (a['FTAG'].mean() / avg_away) if len(a) > 0 else 1.0,
            'away_defense': (a['FTHG'].mean() / avg_home) if len(a) > 0 else 1.0,
        }
        if has_ht and avg_hthg > 0 and avg_htag > 0:
            entry['ht_h_att'] = h['HTHG'].dropna().mean() / avg_hthg if len(h['HTHG'].dropna()) > 0 else 1.0
            entry['ht_h_def'] = h['HTAG'].dropna().mean() / avg_htag if len(h['HTAG'].dropna()) > 0 else 1.0
            entry['ht_a_att'] = a['HTAG'].dropna().mean() / avg_htag if len(a['HTAG'].dropna()) > 0 else 1.0
            entry['ht_a_def'] = a['HTHG'].dropna().mean() / avg_hthg if len(a['HTHG'].dropna()) > 0 else 1.0
        if has_corners and avg_hc > 0 and avg_ac > 0:
            entry['hc_for'] = h['HC'].dropna().mean() / avg_hc if len(h['HC'].dropna()) > 0 else 1.0
            entry['hc_ag'] = h['AC'].dropna().mean() / avg_ac if len(h['AC'].dropna()) > 0 else 1.0
            entry['ac_for'] = a['AC'].dropna().mean() / avg_ac if len(a['AC'].dropna()) > 0 else 1.0
            entry['ac_ag'] = a['HC'].dropna().mean() / avg_hc if len(a['HC'].dropna()) > 0 else 1.0
        if has_cards and avg_hy > 0 and avg_ay > 0:
            entry['hy_for'] = h['HY'].dropna().mean() / avg_hy if len(h['HY'].dropna()) > 0 else 1.0
            entry['hy_ag'] = h['AY'].dropna().mean() / avg_ay if len(h['AY'].dropna()) > 0 else 1.0
            entry['ay_for'] = a['AY'].dropna().mean() / avg_ay if len(a['AY'].dropna()) > 0 else 1.0
            entry['ay_ag'] = a['HY'].dropna().mean() / avg_hy if len(a['HY'].dropna()) > 0 else 1.0
        if has_shots and avg_hs > 0 and avg_as > 0:
            entry['hs_for'] = h['HS'].dropna().mean() / avg_hs if len(h['HS'].dropna()) > 0 else 1.0
            entry['hs_ag'] = h['AS'].dropna().mean() / avg_as if len(h['AS'].dropna()) > 0 else 1.0
            entry['as_for'] = a['AS'].dropna().mean() / avg_as if len(a['AS'].dropna()) > 0 else 1.0
            entry['as_ag'] = a['HS'].dropna().mean() / avg_hs if len(a['HS'].dropna()) > 0 else 1.0
            entry['hst_for'] = h['HST'].dropna().mean() / avg_hst if len(h['HST'].dropna()) > 0 else 1.0
            entry['hst_ag'] = h['AST'].dropna().mean() / avg_ast if len(h['AST'].dropna()) > 0 else 1.0
            entry['ast_for'] = a['AST'].dropna().mean() / avg_ast if len(a['AST'].dropna()) > 0 else 1.0
            entry['ast_ag'] = a['HST'].dropna().mean() / avg_hst if len(a['HST'].dropna()) > 0 else 1.0
        strengths[team] = entry

    meta = {
        'avg_home': avg_home, 'avg_away': avg_away,
        'has_ht': has_ht, 'avg_hthg': avg_hthg, 'avg_htag': avg_htag,
        'has_corners': has_corners, 'avg_hc': avg_hc, 'avg_ac': avg_ac,
        'has_cards': has_cards, 'avg_hy': avg_hy, 'avg_ay': avg_ay,
        'has_shots': has_shots, 'avg_hs': avg_hs, 'avg_as': avg_as,
        'avg_hst': avg_hst, 'avg_ast': avg_ast,
    }
    return strengths, meta, teams


def predict_match(home_team: str, away_team: str, strengths: dict, meta: dict, max_goals: int = 9):
    home_xg = strengths[home_team]['home_attack'] * strengths[away_team]['away_defense'] * meta['avg_home']
    away_xg = strengths[away_team]['away_attack'] * strengths[home_team]['home_defense'] * meta['avg_away']

    h_probs = [poisson.pmf(i, home_xg) for i in range(max_goals + 1)]
    a_probs = [poisson.pmf(j, away_xg) for j in range(max_goals + 1)]
    matrix = np.outer(h_probs, a_probs)

    prob_1 = float(np.sum(np.tril(matrix, -1)))
    prob_x = float(np.sum(np.diag(matrix)))
    prob_2 = float(np.sum(np.triu(matrix, 1)))
    dnb_denom = prob_1 + prob_2

    prob_h_minus15 = float(sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if (i - j) >= 2))
    prob_a_minus15 = float(sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if (j - i) >= 2))

    ou_probs = {}
    for line in [0.5, 1.5, 2.5, 3.5, 4.5]:
        u = float(sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if i + j < line))
        ou_probs[line] = (1.0 - u, u)

    prob_btts_no = float(np.sum(matrix[0, :]) + np.sum(matrix[:, 0]) - matrix[0, 0])
    prob_btts_yes = 1.0 - prob_btts_no
    prob_btts_o25 = float(sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if i > 0 and j > 0 and (i + j) > 2.5))
    prob_1_o25 = float(sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if i > j and (i + j) > 2.5))
    prob_2_o25 = float(sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if j > i and (i + j) > 2.5))
    prob_1_u35 = float(sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if i > j and (i + j) < 3.5))
    prob_2_u35 = float(sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if j > i and (i + j) < 3.5))

    markets = {
        '1 (Домакин)': prob_1,
        'X (Равен)': prob_x,
        '2 (Гост)': prob_2,
        '1X (Двоен шанс)': prob_1 + prob_x,
        'X2 (Двоен шанс)': prob_x + prob_2,
        '12 (Двоен шанс)': prob_1 + prob_2,
        '1 DNB (Равенство няма залог)': (prob_1 / dnb_denom) if dnb_denom > 0 else 0.5,
        '2 DNB (Равенство няма залог)': (prob_2 / dnb_denom) if dnb_denom > 0 else 0.5,
        'Домакин -1.5 AH': prob_h_minus15,
        'Гост +1.5 AH': 1.0 - prob_h_minus15,
        'Гост -1.5 AH': prob_a_minus15,
        'Домакин +1.5 AH': 1.0 - prob_a_minus15,
        'Над 0.5 гола': ou_probs[0.5][0],
        'Под 0.5 гола': ou_probs[0.5][1],
        'Над 1.5 гола': ou_probs[1.5][0],
        'Под 1.5 гола': ou_probs[1.5][1],
        'Над 2.5 гола': ou_probs[2.5][0],
        'Под 2.5 гола': ou_probs[2.5][1],
        'Над 3.5 гола': ou_probs[3.5][0],
        'Под 3.5 гола': ou_probs[3.5][1],
        'Над 4.5 гола': ou_probs[4.5][0],
        'Под 4.5 гола': ou_probs[4.5][1],
        'BTTS - Да': prob_btts_yes,
        'BTTS - Не': prob_btts_no,
        'BTTS Да & Над 2.5': prob_btts_o25,
        '1 & Над 2.5': prob_1_o25,
        '2 & Над 2.5': prob_2_o25,
        '1 & Под 3.5': prob_1_u35,
        '2 & Под 3.5': prob_2_u35,
    }

    for line in [0.5, 1.5, 2.5]:
        uh = float(poisson.cdf(int(line), home_xg))
        ua = float(poisson.cdf(int(line), away_xg))
        markets[f'Домакин Над {line} гола'] = 1.0 - uh
        markets[f'Домакин Под {line} гола'] = uh
        markets[f'Гост Над {line} гола'] = 1.0 - ua
        markets[f'Гост Под {line} гола'] = ua

    markets['Домакин суха мрежа'] = float(poisson.pmf(0, away_xg))
    markets['Гост суха мрежа'] = float(poisson.pmf(0, home_xg))

    ht_h_xg = ht_a_xg = None
    if meta['has_ht'] and meta['avg_hthg'] > 0:
        ht_h_xg = strengths[home_team]['ht_h_att'] * strengths[away_team]['ht_a_def'] * meta['avg_hthg']
        ht_a_xg = strengths[away_team]['ht_a_att'] * strengths[home_team]['ht_h_def'] * meta['avg_htag']
        ht_hp = [poisson.pmf(i, ht_h_xg) for i in range(6)]
        ht_ap = [poisson.pmf(j, ht_a_xg) for j in range(6)]
        ht_m = np.outer(ht_hp, ht_ap)
        markets['HT 1 (Домакин)'] = float(np.sum(np.tril(ht_m, -1)))
        markets['HT X (Равен)'] = float(np.sum(np.diag(ht_m)))
        markets['HT 2 (Гост)'] = float(np.sum(np.triu(ht_m, 1)))
        ht_u05 = float(ht_m[0, 0])
        ht_u15 = float(sum(ht_m[i, j] for i in range(6) for j in range(6) if i + j <= 1))
        markets['HT Над 0.5 гола'] = 1.0 - ht_u05
        markets['HT Под 0.5 гола'] = ht_u05
        markets['HT Над 1.5 гола'] = 1.0 - ht_u15
        markets['HT Под 1.5 гола'] = ht_u15
        markets['HT BTTS - Да'] = float(1.0 - (np.sum(ht_m[0, :]) + np.sum(ht_m[:, 0]) - ht_m[0, 0]))

    exp_corners = None
    if meta['has_corners'] and meta['avg_hc'] > 0:
        exp_hc = strengths[home_team]['hc_for'] * strengths[away_team]['ac_ag'] * meta['avg_hc']
        exp_ac = strengths[away_team]['ac_for'] * strengths[home_team]['hc_ag'] * meta['avg_ac']
        exp_corners = exp_hc + exp_ac
        for line in [7.5, 8.5, 9.5, 10.5, 11.5]:
            p_under = float(poisson.cdf(int(line), exp_corners))
            markets[f'Ъгли Над {line}'] = 1.0 - p_under
            markets[f'Ъгли Под {line}'] = p_under

    exp_cards = None
    if meta['has_cards'] and meta['avg_hy'] > 0:
        exp_hy = strengths[home_team]['hy_for'] * strengths[away_team]['ay_ag'] * meta['avg_hy']
        exp_ay = strengths[away_team]['ay_for'] * strengths[home_team]['hy_ag'] * meta['avg_ay']
        exp_cards = exp_hy + exp_ay
        for line in [2.5, 3.5, 4.5, 5.5]:
            p_under = float(poisson.cdf(int(line), exp_cards))
            markets[f'Картони Над {line}'] = 1.0 - p_under
            markets[f'Картони Под {line}'] = p_under

    exp_hs = exp_as = exp_hst = exp_ast = None
    if meta['has_shots'] and meta['avg_hs'] > 0:
        exp_hs = strengths[home_team]['hs_for'] * strengths[away_team]['as_ag'] * meta['avg_hs']
        exp_as = strengths[away_team]['as_for'] * strengths[home_team]['hs_ag'] * meta['avg_as']
        exp_hst = strengths[home_team]['hst_for'] * strengths[away_team]['ast_ag'] * meta['avg_hst']
        exp_ast = strengths[away_team]['ast_for'] * strengths[home_team]['hst_ag'] * meta['avg_ast']

    scores = [(f"{i}:{j}", float(matrix[i, j])) for i in range(6) for j in range(6)]
    top_scores = sorted(scores, key=lambda x: x[1], reverse=True)[:3]

    return {
        'home_xg': home_xg,
        'away_xg': away_xg,
        'ht_h_xg': ht_h_xg,
        'ht_a_xg': ht_a_xg,
        'exp_corners': exp_corners,
        'exp_cards': exp_cards,
        'exp_hs': exp_hs, 'exp_as': exp_as,
        'exp_hst': exp_hst, 'exp_ast': exp_ast,
        'top_scores': top_scores,
        'markets': markets,
    }



def fetch_match_weather(city_query: str) -> str:
    """Безплатна прогноза за времето през Open-Meteo (без API ключ)."""
    if not city_query.strip():
        return "Не е зададен град."
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city_query.strip(), "count": 1, "language": "bg"},
            timeout=10,
        ).json()
        if not geo.get("results"):
            return f"Градът '{city_query}' не е намерен."
        place = geo["results"][0]
        lat, lon = place["latitude"], place["longitude"]

        w = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,precipitation,wind_speed_10m",
            },
            timeout=10,
        ).json()
        cur = w.get("current", {})
        return (
            f"{place['name']} ({place.get('country', '')}): "
            f"{cur.get('temperature_2m', '?')}°C, "
            f"валежи: {cur.get('precipitation', 0)} мм, "
            f"вятър: {cur.get('wind_speed_10m', '?')} км/ч"
        )
    except Exception as e:
        return f"Грешка при изтегляне на времето: {e}"


def remove_vig_df(book_rows: pd.DataFrame) -> pd.DataFrame:
    no_vig_rows = []
    for (book, mkt_type), grp in book_rows.groupby(['Букмейкър', 'Тип']):
        if mkt_type == 'h2h' and len(grp) == 3:
            imp = 1.0 / grp['Коефициент']
            total_imp = imp.sum()
            for _, r in grp.iterrows():
                fair_p = (1.0 / r['Коефициент']) / total_imp
                no_vig_rows.append({
                    'Букмейкър': book,
                    'Тип': mkt_type,
                    'Изход': r['Изход'],
                    'Коеф.': r['Коефициент'],
                    'Марж %': round((total_imp - 1.0) * 100, 2),
                    'No-Vig %': round(fair_p * 100, 1),
                    'No-Vig коеф.': round(1.0 / fair_p, 2),
                })
    return pd.DataFrame(no_vig_rows)


def fetch_odds_api(api_key: str, sport_key: str, home_team: str, away_team: str):
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
    params = {
        "apiKey": api_key,
        "regions": "eu",
        "markets": "h2h,totals",
        "oddsFormat": "decimal",
    }
    resp = requests.get(url, params=params, timeout=15)
    if resp.status_code != 200:
        return None, f"Грешка от The Odds API ({resp.status_code}): {resp.text[:150]}"
    events = resp.json()
    h_low, a_low = home_team.lower().split()[0], away_team.lower().split()[0]
    for ev in events:
        if h_low in ev.get('home_team', '').lower() and a_low in ev.get('away_team', '').lower():
            rows = []
            for book in ev.get('bookmakers', []):
                b_name = book['title']
                for mkt in book.get('markets', []):
                    m_key = mkt['key']
                    for out in mkt.get('outcomes', []):
                        rows.append({
                            "Букмейкър": b_name,
                            "Тип": m_key,
                            "Изход": f"{out['name']} {out.get('point', '')}".strip(),
                            "Коефициент": float(out['price']),
                        })
            return pd.DataFrame(rows), None
    return None, "Мачът не е намерен в предстоящите срещи на The Odds API."


def build_ai_prompt(league_name: str, home: str, away: str, pred: dict,
                    h_form: dict, a_form: dict, rows: list, lookback_n: int,
                    venue_mode: str, bookie_summary: str, weather_info: str) -> str:
    h_col = f"{home} (посл. {lookback_n})"
    a_col = f"{away} (посл. {lookback_n})"
    market_lines = "\n".join([
        f"- {r['Пазар']}: шанс {r['Шанс %']:.1f}% (мин. {r['Мин. коеф.']}) | "
        f"{home}: {r[h_col]} | {away}: {r[a_col]} | БГ коеф.: {r['БГ коеф.']} | EV: {r['EV %']}"
        for r in rows
    ])
    scores_str = ", ".join([f"{s} ({p*100:.1f}%)" for s, p in pred['top_scores']])
    ht_str = f"{home} {pred['ht_h_xg']:.2f} | {away} {pred['ht_a_xg']:.2f}" if pred['ht_h_xg'] is not None else "няма данни"
    corners_str = f"{pred['exp_corners']:.1f}" if pred['exp_corners'] else "няма данни"
    cards_str = f"{pred['exp_cards']:.1f}" if pred['exp_cards'] else "няма данни"
    shots_str = (
        f"{home} {pred['exp_hs']:.1f} ({pred['exp_hst']:.1f} в целта) | "
        f"{away} {pred['exp_as']:.1f} ({pred['exp_ast']:.1f} в целта)"
        if pred['exp_hs'] is not None else "няма данни"
    )

    return (
        f"Ти си професионален футболен анализатор, фокусиран върху Value Betting.\n"
        f"Анализирай мача: {home} vs {away} ({league_name})\n\n"
        f"1. ОЧАКВАНИ ПОКАЗАТЕЛИ ОТ МОДЕЛА:\n"
        f"- Голове (краен): {home} {pred['home_xg']:.2f} | {away} {pred['away_xg']:.2f}\n"
        f"- Голове (1-во полувреме): {ht_str}\n"
        f"- Топ 3 точни резултата: {scores_str}\n"
        f"- Очаквани общо ъгли: {corners_str}\n"
        f"- Очаквани общо жълти картони: {cards_str}\n"
        f"- Очаквани удари: {shots_str}\n\n"
        f"2. ТЕКУЩА ФОРМА (последни {h_form['games']} мача):\n"
        f"- {home}: {h_form['form']} ({h_form['points']} т., вкарва {h_form['gf_avg']:.2f}, допуска {h_form['ga_avg']:.2f})\n"
        f"- {away}: {a_form['form']} ({a_form['points']} т., вкарва {a_form['gf_avg']:.2f}, допуска {a_form['ga_avg']:.2f})\n\n"
        f"3. МЕЖДУНАРОДНИ БУКМЕЙКЪРИ И NO-VIG:\n{bookie_summary}\n\n"
        f"4. ВРЕМЕ НА МАЧА (Open-Meteo):\n{weather_info}\n\n"
        f"5. ВСИЧКИ ПАЗАРИ (Филтър терен: {venue_mode}, последни {lookback_n} мача):\n{market_lines}\n\n"
        f"Напиши ясен, структуриран анализ на български (до 300 думи):\n"
        f"- **Сценарий на мача** (темпо, голове, 1-во полувреме, очакван точен резултат, влияние на времето).\n"
        f"- **Топ 3–4 най-силни пазара** (съчетавайки модела, тренда в последните {lookback_n} мача и EV/No-Vig).\n"
        f"- **Основен риск**, за който да внимавам преди залог."
    )


def ask_gemini_analysis(api_key: str, prompt: str, model: str = "gemini-3.5-flash-lite") -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    for attempt in range(3):
        resp = requests.post(url, json=payload, timeout=45)
        if resp.status_code == 200:
            data = resp.json()
            parts = data["candidates"][0]["content"].get("parts", [])
            return "\n".join(p.get("text", "") for p in parts if "text" in p)
        if resp.status_code == 503 and attempt < 2:
            time.sleep(3)
            continue
        return f"Грешка от Gemini API ({resp.status_code}): {resp.text[:250]}"
    return "Грешка: моделът не отговори след 3 опита."


LOG_COLUMNS = ['Дата', 'Лига', 'Домакин', 'Гост', 'Пазар', 'Шанс_%', 'Мин_коеф',
               'БГ_коеф', 'EV_%', 'Затварящ_коеф', 'Резултат']


def log_result(league_name: str, home: str, away: str, market: str,
               prob: float, fair_odds: float, bookie_odds: float, ev: float):
    file_exists = os.path.exists(LOG_FILE)
    with open(LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(LOG_COLUMNS)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            league_name, home, away, market,
            round(prob * 100, 1), round(fair_odds, 2),
            round(bookie_odds, 2), round(ev * 100, 1),
            "", "Чакащ"
        ])

def _af_get(api_key: str, endpoint: str, params: dict):
    url = f"https://v3.football.api-sports.io/{endpoint}"
    headers = {"x-apisports-key": api_key}
    resp = requests.get(url, headers=headers, params=params, timeout=15)
    if resp.status_code != 200:
        return None, f"API-Football грешка ({resp.status_code}): {resp.text[:150]}"
    data = resp.json()
    if data.get("errors"):
        return None, f"API-Football грешка: {data['errors']}"
    return data.get("response", []), None


def fetch_team_player_props(api_key: str, league_id: int, team_name: str, season: int = API_FOOTBALL_SEASON):
    teams_resp, err = _af_get(api_key, "teams", {"search": team_name.split()[0], "league": league_id, "season": season})
    if err or not teams_resp:
        return None, err or f"Отборът '{team_name}' не е намерен в API-Football."
    team_id = teams_resp[0]["team"]["id"]

    players_resp, err = _af_get(api_key, "players", {"team": team_id, "season": season, "page": 1})
    if err or not players_resp:
        return None, err or "Няма върнати данни за играчи."

    rows = []
    for item in players_resp:
        p = item.get("player", {})
        stats_list = item.get("statistics", [])
        if not stats_list:
            continue
        s = stats_list[0]
        games = s.get("games", {}) or {}
        apps = games.get("appearences") or 0
        mins = games.get("minutes") or 0
        if apps == 0 or mins == 0:
            continue
        p90 = mins / 90.0
        shots = s.get("shots", {}) or {}
        goals = s.get("goals", {}) or {}
        cards = s.get("cards", {}) or {}
        fouls = s.get("fouls", {}) or {}

        rows.append({
            "Играч": p.get("name", "?"),
            "Позиция": games.get("position", "-"),
            "Мачове": apps,
            "Минути": mins,
            "Удари/90": round((shots.get("total") or 0) / p90, 2),
            "Точни удари/90": round((shots.get("on") or 0) / p90, 2),
            "Голове/90": round((goals.get("total") or 0) / p90, 2),
            "Асист./90": round((goals.get("assists") or 0) / p90, 2),
            "Ж. картони/90": round((cards.get("yellow") or 0) / p90, 2),
            "Фалове/90": round((fouls.get("committed") or 0) / p90, 2),
        })
    return pd.DataFrame(rows), None
PLAYER_PROP_MARKETS = {
    "Удари в целта (Player Shots on Target)": "player_shots_on_target",
    "Общо удари (Player Shots)": "player_shots",
    "Голмайстор по всяко време (Anytime Goalscorer)": "player_goal_scorer_anytime",
    "Първи голмайстор (First Goalscorer)": "player_first_goal_scorer",
    "Асистенция (Player Assists)": "player_assists",
}


def find_odds_api_event_id(api_key: str, sport_key: str, home_team: str, away_team: str):
    """Намира event_id на мача (0 кредита в The Odds API)."""
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/events/"
    resp = requests.get(url, params={"apiKey": api_key}, timeout=15)
    if resp.status_code != 200:
        return None, None, f"Грешка от The Odds API ({resp.status_code}): {resp.text[:150]}"

    events = resp.json()
    h_low, a_low = home_team.lower().split()[0], away_team.lower().split()[0]
    for ev in events:
        if h_low in ev.get("home_team", "").lower() and a_low in ev.get("away_team", "").lower():
            label = f"{ev.get('home_team')} vs {ev.get('away_team')} ({ev.get('commence_time', '')[:10]})"
            return ev["id"], label, None
    return None, None, "Мачът не е намерен в предстоящите срещи на The Odds API."


def fetch_player_props_odds_api(api_key: str, sport_key: str, event_id: str,
                                market_keys: list, regions: str = "eu,uk"):
    """Изтегля Player Props коефициенти за конкретен мач."""
    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/events/{event_id}/odds/"
    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": ",".join(market_keys),
        "oddsFormat": "decimal",
    }
    resp = requests.get(url, params=params, timeout=15)
    remaining = resp.headers.get("x-requests-remaining", "?")
    if resp.status_code != 200:
        return None, remaining, f"Грешка от The Odds API ({resp.status_code}): {resp.text[:200]}"

    data = resp.json()
    rows = []
    for book in data.get("bookmakers", []):
        b_name = book.get("title", "?")
        for mkt in book.get("markets", []):
            m_key = mkt.get("key", "")
            for out in mkt.get("outcomes", []):
                price = float(out.get("price", 0))
                rows.append({
                    "Пазар": m_key,
                    "Букмейкър": b_name,
                    "Играч": out.get("description", out.get("name", "?")),
                    "Тип": out.get("name", ""),
                    "Линия": out.get("point", "-"),
                    "Коеф.": price,
                    "Имплиц. %": round((1.0 / price) * 100, 1) if price > 1.0 else 0.0,
                })
    return pd.DataFrame(rows), remaining, None

AI_HISTORY_FILE = os.path.join(BASE_DIR, "ai_history.json")


def load_ai_history() -> list:
    if os.path.exists(AI_HISTORY_FILE):
        try:
            with open(AI_HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_ai_history_entry(league: str, home: str, away: str, model: str, text: str):
    history = load_ai_history()
    history.insert(0, {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "league": league,
        "match": f"{home} vs {away}",
        "model": model,
        "analysis": text,
    })
    with open(AI_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[:200], f, ensure_ascii=False, indent=2)

# --- ИНТЕРФЕЙС ---
st.title("⚽ AI Футболен Value Analyzer")


with st.sidebar:
    st.header("Настройки")
    league_name = st.selectbox("Избери лига", list(LEAGUES.keys()))
    league_code, sport_key = LEAGUES[league_name]
    include_prev = st.checkbox("Включи миналия сезон (25/26) за историята", value=True)
    auto_ai = st.checkbox("🤖 Автоматично обновявай AI анализа", value=False)
    gemini_model = st.selectbox("Gemini модел", GEMINI_MODELS, index=0)

    if st.button("🔄 Обнови данните", use_container_width=True):
        with st.spinner("Изтегляне на актуални мачове..."):
            get_league_data(league_code, include_prev=include_prev, force_update=True)
        st.session_state.pop("ai_cache", None)
        st.success("Данните са обновени!")

    st.markdown("---")
    st.subheader("API ключове")
    saved_keys = load_keys()
    odds_api_key = st.text_input(
        "The Odds API ключ",
        value=saved_keys.get("odds_api_key", ""),
        type="password",
        help="500 безплатни заявки/месец от the-odds-api.com",
    )
    gemini_api_key = st.text_input(
        "Gemini API ключ (AI анализ)",
        value=saved_keys.get("gemini_api_key", ""),
        type="password",
        help="Безплатен ключ от aistudio.google.com",
    )
    api_football_key = st.text_input(
        "API-Football ключ (Player Props)",
        value=saved_keys.get("api_football_key", ""),
        type="password",
        help="Безплатен ключ от dashboard.api-football.com (~100 заявки/ден)",
    )
    if st.button("💾 Запази ключовете", use_container_width=True):
        save_keys(odds_api_key.strip(), gemini_api_key.strip(), api_football_key.strip())
        st.success("Ключовете са запазени в config.json!")
        st.success("Данните са обновени!")

    st.markdown("---")
    st.subheader("API ключове")
    saved_keys = load_keys()

try:
    curr_df, full_df = get_league_data(league_code, include_prev=include_prev)
    strengths, meta, teams = calculate_strengths(curr_df)
    st.sidebar.caption(f"Текущ сезон: **{len(curr_df)}** | С история: **{len(full_df)}** мача")
except Exception as e:
    st.error(f"Грешка при зареждане на данните: {e}")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("Домакин", teams, index=0)
with col2:
    away_team = st.selectbox("Гост", teams, index=1 if len(teams) > 1 else 0)

if home_team == away_team:
    st.warning("Избери два различни отбора.")
    st.stop()

match_key = f"{league_code}_{home_team}_{away_team}"
pred = predict_match(home_team, away_team, strengths, meta)
h_form = get_team_recent_form(full_df, home_team, 5)
a_form = get_team_recent_form(full_df, away_team, 5)

st.markdown("---")
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Очаквани голове: {home_team}", f"{pred['home_xg']:.2f}", format_form_badges(h_form['form']))
m2.metric(f"Очаквани голове: {away_team}", f"{pred['away_xg']:.2f}", format_form_badges(a_form['form']))
m3.metric("Очаквани ъгли (общо)", f"{pred['exp_corners']:.1f}" if pred['exp_corners'] else "Няма данни")
m4.metric("Очаквани картони (общо)", f"{pred['exp_cards']:.1f}" if pred['exp_cards'] else "Няма данни")

s1, s2, s3 = st.columns(3)
scores_badge = "  |  ".join([f"**{s}** ({p*100:.1f}%)" for s, p in pred['top_scores']])
s1.markdown(f"🎯 **Топ 3 точни резултата:** {scores_badge}")
if pred['ht_h_xg'] is not None:
    s2.markdown(f"⏱️ **1-во полувреме xG:** {pred['ht_h_xg']:.2f} – {pred['ht_a_xg']:.2f}")
if pred['exp_hs'] is not None:
    s3.markdown(f"👟 **Удари (в целта):** {pred['exp_hs']:.1f} ({pred['exp_hst']:.1f}) – {pred['exp_as']:.1f} ({pred['exp_ast']:.1f})")

# --- ТАБОВЕ ---
tab_markets, tab_bookies, tab_players, tab_ai, tab_tracker = st.tabs([
    "📊 Пазари, Форма & EV",
    "🏦 Букмейкъри & No-Vig",
    "👤 Player Props",
    "🤖 AI Анализ",
    "📈 Тракер (CLV & Yield)"
])
with tab_players:
    st.write("Актуални **Player Props коефициенти** за текущия сезон през **The Odds API**.")
    if not odds_api_key:
        st.info("Въведи безплатен **The Odds API ключ** в лявото меню и го запази.")
    else:
        selected_labels = st.multiselect(
            "Избери пазари за изтегляне (1 кредит на пазар на регион):",
            list(PLAYER_PROP_MARKETS.keys()),
            default=[
                "Удари в целта (Player Shots on Target)",
                "Голмайстор по всяко време (Anytime Goalscorer)",
            ],
            key=f"pp_mkts_{match_key}",
        )
        regions_opt = st.radio(
            "Регион (букмейкъри):",
            ["eu", "uk", "eu,uk"],
            index=0,
            horizontal=True,
            key=f"pp_reg_{match_key}",
            help="eu = 1x кредит (най-икономично), eu,uk = 2x кредити (повече player props)",
        )

        pp_cache_key = f"odds_pp_{match_key}"
        if st.button("📥 Изтегли Player Props (The Odds API)", key=f"pp_odds_btn_{match_key}"):
            if not selected_labels:
                st.warning("Избери поне един пазар.")
            else:
                with st.spinner("Търсене на мача и Player Props коефициентите..."):
                    ev_id, ev_label, ev_err = find_odds_api_event_id(
                        odds_api_key, sport_key, home_team, away_team
                    )
                    if ev_err:
                        st.warning(ev_err)
                    else:
                        m_keys = [PLAYER_PROP_MARKETS[lbl] for lbl in selected_labels]
                        pp_df, rem, pp_err = fetch_player_props_odds_api(
                            odds_api_key, sport_key, ev_id, m_keys, regions=regions_opt
                        )
                        if pp_err:
                            st.warning(pp_err)
                        else:
                            st.session_state[pp_cache_key] = (pp_df, ev_label, rem)

        cached_pp = st.session_state.get(pp_cache_key)
        if cached_pp is not None:
            pp_df, ev_label, rem = cached_pp
            st.caption(f"🎯 **Мач:** {ev_label}  |  🔋 **Оставащи кредити (The Odds API):** {rem}")
            if len(pp_df) == 0:
                st.info("Букмейкърите още не са пуснали избраните Player Props за този мач.")
            else:
                player_filter = st.text_input(
                    "Филтър по играч (по желание):",
                    value="",
                    placeholder="напр. Salah, Haaland, Saka...",
                    key=f"pp_flt_{match_key}",
                )
                view_df = pp_df.copy()
                if player_filter.strip():
                    view_df = view_df[view_df["Играч"].str.contains(player_filter.strip(), case=False, na=False)]
                st.dataframe(
                    view_df.sort_values(["Пазар", "Играч", "Коеф."], ascending=[True, True, False]),
                    use_container_width=True,
                    hide_index=True,
                )

with tab_markets:
    f1, f2 = st.columns([2, 2])
    with f1:
        lookback_n = st.radio("Брой последни мачове за статистика по пазар:", [5, 10, 15, 20], horizontal=True, index=1)
    with f2:
        venue_mode = st.radio("Филтър терен:", ["Всички мачове", "Само домакин у дома / гост навън"], horizontal=True)
    venue_only = venue_mode != "Всички мачове"

    with st.expander("Въведи най-добрия коефициент от БГ букмейкъри (по желание)"):
        market_names = list(pred['markets'].keys())
        odds_cols = st.columns(4)
        bookie_odds = {}
        for i, market in enumerate(market_names):
            with odds_cols[i % 4]:
                val = st.number_input(market, min_value=0.0, value=0.0, step=0.05, format="%.2f",
                                      key=f"{home_team}_{away_team}_{market}")
                if val > 1.0:
                    bookie_odds[market] = val

    rows = []
    for market, prob in pred['markets'].items():
        fair = 1 / prob if prob > 0 else float('inf')
        h_hit = calc_hit_rate(full_df, home_team, market, lookback_n, venue_only=venue_only, as_home=True)
        a_hit = calc_hit_rate(full_df, away_team, market, lookback_n, venue_only=venue_only, as_home=False)

        if market in bookie_odds:
            o = bookie_odds[market]
            ev = (prob * o) - 1
            if ev >= 0.03:
                status = "VALUE!"
            elif ev > 0:
                status = "Малък +"
            else:
                status = "Пропусни"
            ev_str = f"{ev * 100:+.1f}%"
            o_str = f"{o:.2f}"
        else:
            status, ev_str, o_str, ev = "-", "-", "-", None

        rows.append({
            "Пазар": market,
            f"{home_team} (посл. {lookback_n})": h_hit,
            f"{away_team} (посл. {lookback_n})": a_hit,
            "Шанс %": round(prob * 100, 1),
            "Мин. коеф.": f"{fair:.2f}",
            "БГ коеф.": o_str,
            "EV %": ev_str,
            "Статус": status,
            "_prob": prob, "_fair": fair, "_ev": ev,
        })

    pos_ev_rows = sorted([r for r in rows if r["_ev"] is not None and r["_ev"] > 0], key=lambda x: x["_ev"], reverse=True)
    if pos_ev_rows:
        st.caption("🏆 Топ намерени Value предложения")
        top_items = pos_ev_rows[:3]
        t_cols = st.columns(len(top_items))
        for c, item in zip(t_cols, top_items):
            c.metric(item["Пазар"], f"EV {item['EV %']}", f"Коеф. {item['БГ коеф.']} (мин. {item['Мин. коеф.']})")
    else:
        st.caption("🔥 Топ 3 пазара по статистическа вероятност")
        top_items = sorted(rows, key=lambda x: x["_prob"], reverse=True)[:3]
        t_cols = st.columns(3)
        for c, item in zip(t_cols, top_items):
            c.metric(item["Пазар"], f"{item['Шанс %']:.1f}%", f"Мин. коеф. {item['Мин. коеф.']}")

    show_cols = [
        "Пазар",
        f"{home_team} (посл. {lookback_n})",
        f"{away_team} (посл. {lookback_n})",
        "Шанс %", "Мин. коеф.", "БГ коеф.", "EV %", "Статус"
    ]
    display_df = pd.DataFrame(rows)[show_cols]

    def highlight_status(val):
        if val == "VALUE!":
            return "background-color: #1e4620; color: #a5d6a7; font-weight: bold;"
        elif val == "Малък +":
            return "background-color: #4a3f15; color: #ffe082;"
        elif val == "Пропусни":
            return "background-color: #4a1c1c; color: #ef9a9a;"
        return ""

    st.dataframe(
        display_df.style.map(highlight_status, subset=["Статус"]),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Шанс %": st.column_config.ProgressColumn(
                "Шанс %",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
        },
    )

    if pos_ev_rows:
        if st.button("💾 Запиши положителните EV залози в тракера"):
            saved = 0
            for r in pos_ev_rows:
                log_result(league_name, home_team, away_team, r["Пазар"],
                           r["_prob"], r["_fair"], bookie_odds[r["Пазар"]], r["_ev"])
                saved += 1
            st.success(f"Записани са {saved} залога в тракера!")

with tab_bookies:
    st.write("Сравнение на коефициенти от международни букмейкъри и изчисляване на **No-Vig (чисти)** вероятности без маржа.")
    if not odds_api_key:
        st.info("Въведи безплатен **The Odds API ключ** в лявото меню и го запази.")
    else:
        if st.button("🔍 Изтегли коефициенти и No-Vig"):
            with st.spinner("Търсене в букмейкърите..."):
                odds_df, err = fetch_odds_api(odds_api_key, sport_key, home_team, away_team)
            if err:
                st.warning(err)
            else:
                st.session_state[f"odds_{match_key}"] = odds_df

        cached_odds = st.session_state.get(f"odds_{match_key}")
        if cached_odds is not None:
            st.subheader("Чисти (No-Vig) вероятности за 1X2")
            nv_df = remove_vig_df(cached_odds)
            if len(nv_df) > 0:
                pinnacle = nv_df[nv_df['Букмейкър'].str.contains('Pinnacle', case=False, na=False)]
                st.dataframe(pinnacle if len(pinnacle) > 0 else nv_df.head(9), use_container_width=True, hide_index=True)
            st.subheader("Всички намерени коефициенти")
            st.dataframe(cached_odds, use_container_width=True, hide_index=True)

with tab_ai:
    city_input = st.text_input(
        "Град на мача (за безплатна прогноза на времето от Open-Meteo):",
        value="",
        placeholder="напр. London, Madrid, Milan, Munich...",
        key=f"city_{match_key}",
    )
    weather_info = fetch_match_weather(city_input) if city_input else "Не е зададен град."
    st.caption(f"🌦️ **Време:** {weather_info}")

    if not gemini_api_key:
        st.info("Въведи безплатен **Gemini API ключ** в лявото меню и го запази.")
    else:
        cached_odds = st.session_state.get(f"odds_{match_key}")
        if cached_odds is not None:
            nv_df = remove_vig_df(cached_odds)
            bookie_summary = (nv_df.head(12).to_string(index=False) if len(nv_df) > 0
                              else cached_odds.head(15).to_string(index=False))
        else:
            bookie_summary = "Не са изтеглени коефициенти от The Odds API."

        prompt = build_ai_prompt(
            league_name, home_team, away_team, pred,
            h_form, a_form, rows, lookback_n, venue_mode,
            bookie_summary, weather_info
        )
        extra_info = []
        if pred.get("exp_hs") is not None:
            extra_info.append(
                f"Очаквани удари: {home_team} {pred['exp_hs']:.1f} - {away_team} {pred['exp_as']:.1f}\n"
                f"Очаквани точни удари: {home_team} {pred['exp_hst']:.1f} - {away_team} {pred['exp_ast']:.1f}"
            )
        cached_pp = st.session_state.get(f"odds_pp_{match_key}")
        if cached_pp is not None and len(cached_pp[0]) > 0:
            extra_info.append(
                "Player Props коефициенти (извадка):\n"
                + cached_pp[0].head(30).to_string(index=False)
            )
        if extra_info:
            prompt += "\n\n" + "\n\n".join(extra_info) 
        prompt_hash = hashlib.md5(f"{prompt}_{gemini_model}".encode("utf-8")).hexdigest()

        if "ai_cache" not in st.session_state:
            st.session_state["ai_cache"] = {}

        force_regen = st.button("🔄 Обнови AI анализа ръчно")
        if force_regen or (auto_ai and prompt_hash not in st.session_state["ai_cache"]):
            with st.spinner(f"AI ({gemini_model}) анализира статистиката..."):
             result_text = ask_gemini_analysis(
                    gemini_api_key, prompt, model=gemini_model
                )
            st.session_state["ai_cache"][prompt_hash] = result_text
            if not result_text.startswith("Грешка"):
                    save_ai_history_entry(league_name, home_team, away_team, gemini_model, result_text)

        if prompt_hash in st.session_state["ai_cache"]:
            st.markdown(st.session_state["ai_cache"][prompt_hash])
        else:
            st.info("Включи „Автоматично обновявай AI анализа“ вляво или натисни бутона по-горе.")
result_text = ask_gemini_analysis(
                    gemini_api_key, prompt, model=gemini_model
                )
st.session_state["ai_cache"][prompt_hash] = result_text
if not result_text.startswith("Грешка"):
                    save_ai_history_entry(league_name, home_team, away_team, gemini_model, result_text)

with tab_tracker:
    st.write("Избери статуса на всеки мач от падащото меню в колоната **Резултат** и натисни **Запази промените**.")

    STATUS_MAP = {"W": "Печеливш", "L": "Губещ", "P": "Чакащ", "V": "Отменен"}

    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE)
        for col in LOG_COLUMNS:
            if col not in log_df.columns:
                log_df[col] = "" if col == "Затварящ_коеф" else ("Чакащ" if col == "Резултат" else 0.0)
        log_df = log_df[LOG_COLUMNS]
        log_df['Резултат'] = log_df['Резултат'].astype(str).replace(STATUS_MAP)
        log_df.loc[~log_df['Резултат'].isin(STATUS_MAP.values()), 'Резултат'] = "Чакащ"

        edited_df = st.data_editor(
            log_df,
            use_container_width=True,
            hide_index=True,
            num_rows="dynamic",
            column_config={
                "Резултат": st.column_config.SelectboxColumn(
                    "Резултат",
                    options=["Чакащ", "Печеливш", "Губещ", "Отменен"],
                    required=True,
                )
            },
        )

        if st.button("💾 Запази промените в тракера"):
            edited_df.to_csv(LOG_FILE, index=False)
            st.success("Тракерът е обновен!")

        def row_profit(r):
            res = r['Резултат']
            try:
                odds = float(r['БГ_коеф'])
            except Exception:
                odds = 0.0
            if res == "Печеливш" and odds > 1.0:
                return round(odds - 1.0, 2)
            elif res == "Губещ":
                return -1.0
            return 0.0

        summary_df = edited_df.copy()
        summary_df['Печалба (u)'] = summary_df.apply(row_profit, axis=1)

        settled = summary_df[summary_df['Резултат'].isin(["Печеливш", "Губещ"])]
        if len(settled) > 0:
            wins = (settled['Резултат'] == "Печеливш").sum()
            losses = (settled['Резултат'] == "Губещ").sum()
            total_bets = len(settled)
            win_rate = wins / total_bets * 100.0
            profit_units = settled['Печалба (u)'].sum()
            yield_pct = profit_units / total_bets * 100.0

            clv_vals = []
            for _, r in edited_df.iterrows():
                try:
                    taken = float(r['БГ_коеф'])
                    close = float(r['Затварящ_коеф'])
                    if close > 1.0:
                        clv_vals.append((taken / close - 1.0) * 100.0)
                except Exception:
                    pass
            avg_clv = np.mean(clv_vals) if len(clv_vals) > 0 else 0.0

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Печеливши", f"{wins} ({win_rate:.0f}%)")
            k2.metric("Губещи", f"{losses}")
            k3.metric("Печалба (units)", f"{profit_units:+.2f}")
            k4.metric("Yield (ROI %)", f"{yield_pct:+.1f}%")
            k5.metric("Средно CLV %", f"{avg_clv:+.1f}%" if len(clv_vals) > 0 else "-")

        st.subheader("Цветна справка на резултатите")

        def color_result(val):
            if val == "Печеливш":
                return "background-color: #1e4620; color: #a5d6a7; font-weight: bold;"
            elif val == "Губещ":
                return "background-color: #4a1c1c; color: #ef9a9a; font-weight: bold;"
            elif val == "Чакащ":
                return "background-color: #4a3f15; color: #ffe082;"
            return ""

        st.dataframe(
            summary_df[['Дата', 'Домакин', 'Гост', 'Пазар', 'БГ_коеф', 'EV_%', 'Резултат', 'Печалба (u)']]
            .style.map(color_result, subset=['Резултат']),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Още няма записани анализи в тракера.")
