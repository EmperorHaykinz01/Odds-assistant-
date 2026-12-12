"""Football 2-5 odds slip assistant.

Data: API-Football (fixtures, odds, standings, H2H) + football-data.org (recent results).
Brain: Hugging Face Inference router (OpenAI-compatible chat API).
Secrets needed (Space Settings -> Variables and secrets):
    API_FOOTBALL_KEY, FOOTBALL_DATA_KEY, HF_TOKEN
"""
import os, re, json, math, time, difflib, itertools, datetime as dt
import requests

AF_KEY = os.environ.get("API_FOOTBALL_KEY", "")
FD_KEY = os.environ.get("FOOTBALL_DATA_KEY", "")
HF_TOKEN = os.environ.get("GROQ_API_KEY", "") or os.environ.get("HF_TOKEN", "")

MODELS = [m for m in [
    os.environ.get("MODEL_ID", ""),
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
] if m]


# API-Football league id -> (name, football-data.org code or None)
LEAGUES = {
    39: ("Premier League", "PL"),
    140: ("La Liga", "PD"),
    135: ("Serie A", "SA"),
    78: ("Bundesliga", "BL1"),
    61: ("Ligue 1", "FL1"),
    2: ("Champions League", "CL"),
    3: ("Europa League", None),
    88: ("Eredivisie", "DED"),
    94: ("Primeira Liga", "PPL"),
    40: ("Championship", "ELC"),
    71: ("Brasileirao", "BSA"),
    203: ("Super Lig", None),
    144: ("Belgian Pro League", None),
    253: ("MLS", None),
}
MAX_LEAGUES = 7          # protects the 100 requests/day free limit
LEG_MIN_ODDS, LEG_MAX_ODDS, LEG_MIN_PROB = 1.15, 2.40, 0.50
MIN_SLIP_EV = 0.97       # joint prob * total odds must reach this, else "no value"

# ---------------------------------------------------------------- caching
CACHE_FILE = "/tmp/football_cache.json"
_mem = {}


def cached(key, ttl, fn):
    now = time.time()
    if key in _mem and now - _mem[key][0] < ttl:
        return _mem[key][1]
    try:
        with open(CACHE_FILE) as fh:
            disk = json.load(fh)
    except Exception:
        disk = {}
    if key in disk and now - disk[key][0] < ttl:
        _mem[key] = disk[key]
        return disk[key][1]
    val = fn()  # raises on error, so errors are never cached
    _mem[key] = [now, val]
    disk[key] = [now, val]
    try:
        with open(CACHE_FILE, "w") as fh:
            json.dump(disk, fh)
    except Exception:
        pass
    return val


# ---------------------------------------------------------------- API calls
def af(path, **params):
    r = requests.get("https://v3.football.api-sports.io/" + path,
                     headers={"x-apisports-key": AF_KEY}, params=params, timeout=25)
    r.raise_for_status()
    j = r.json()
    if j.get("errors"):
        raise RuntimeError(f"API-Football says: {j['errors']}")
    return j


def fd(path, **params):
    r = requests.get("https://api.football-data.org/v4/" + path,
                     headers={"X-Auth-Token": FD_KEY}, params=params, timeout=25)
    r.raise_for_status()
    return r.json()


def llm(messages, max_tokens=1300):
    last = None
    for m in MODELS:
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
                json={"model": m, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3},
                timeout=90)
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
                json={"model": m, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3},
                timeout=90)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            last = f"{m}: HTTP {r.status_code} {r.text[:160]}"
        except Exception as e:
            last = f"{m}: {e}"
    raise RuntimeError(last or "no model available")


# ---------------------------------------------------------------- data helpers
def parse_odds(bookmakers):
    if not bookmakers:
        return {}
    bm = next((b for b in bookmakers if b.get("id") == 8), bookmakers[0])  # prefer Bet365
    out = {}
    for bet in bm.get("bets", []):
        try:
            out[str(bet["id"])] = {v["value"]: float(v["odd"]) for v in bet["values"]}
        except Exception:
            continue
    return out


def get_odds(lid, season, date):
    out, page = {}, 1
    while page <= 3:
        j = af("odds", date=date, league=lid, season=season, page=page)
        for item in j["response"]:
            out[str(item["fixture"]["id"])] = parse_odds(item.get("bookmakers", []))
        if page >= (j.get("paging") or {}).get("total", 1):
            break
        page += 1
    return out


def get_standings(lid, season):
    j = af("standings", league=lid, season=season)
    rows = []
    for lg in j["response"]:
        for grp in lg["league"]["standings"]:
            rows += grp
    return rows


def norm(name):
    n = name.lower().replace("-", " ").replace(".", " ").replace("'", "")
    n = re.sub(r"\b(fc|cf|afc|ac|as|sc|sv|fk|cd|ud|rc|us|ssc|1899|1909|calcio)\b", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def get_recent(code):
    """last-6 results per team from football-data.org (free tier, delayed)."""
    today = dt.date.today()
    j = fd(f"competitions/{code}/matches", status="FINISHED",
           dateFrom=(today - dt.timedelta(days=60)).isoformat(), dateTo=today.isoformat())
    teams = {}
    for m in sorted(j.get("matches", []), key=lambda x: x["utcDate"]):
        ft = (m.get("score") or {}).get("fullTime") or {}
        gh, ga = ft.get("home"), ft.get("away")
        if gh is None or ga is None:
            continue
        for side, gf, gagainst in (("homeTeam", gh, ga), ("awayTeam", ga, gh)):
            nm = norm(m[side]["name"])
            teams.setdefault(nm, []).append((gf, gagainst))
    out = {}
    for nm, res in teams.items():
        last = res[-6:]
        n = len(last)
        out[nm] = {"gf": sum(g[0] for g in last) / n, "ga": sum(g[1] for g in last) / n, "n": n,
                   "seq": "".join("W" if g[0] > g[1] else "D" if g[0] == g[1] else "L" for g in last)}
    return out


def match_recent(recent, name):
    if not recent:
        return None
    k = norm(name)
    if k in recent:
        return recent[k]
    c = difflib.get_close_matches(k, list(recent.keys()), n=1, cutoff=0.6)
    return recent[c[0]] if c else None


def get_h2h(hid, aid):
    j = af("fixtures/headtohead", h2h=f"{hid}-{aid}", last=5)
    hw = aw = d = 0
    goals = 0
    n = 0
    for f in j["response"]:
        gh, ga = f["goals"]["home"], f["goals"]["away"]
        if gh is None or ga is None:
            continue
        n += 1
        goals += gh + ga
        if f["teams"]["home"]["id"] != hid:
            gh, ga = ga, gh
        if gh > ga:
            hw += 1
        elif gh < ga:
            aw += 1
        else:
            d += 1
    return {"meetings": n, "home_team_wins": hw, "draws": d, "away_team_wins": aw,
            "avg_goals": round(goals / n, 2) if n else None}


# ---------------------------------------------------------------- model
def pois(lam, k):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def match_probs(lh, la, n=9):
    home = draw = away = o25 = o15 = btts = 0.0
    for i in range(n):
        pi = pois(lh, i)
        for j in range(n):
            p = pi * pois(la, j)
            if i > j:
                home += p
            elif i == j:
                draw += p
            else:
                away += p
            if i + j >= 3:
                o25 += p
            if i + j >= 2:
                o15 += p
            if i > 0 and j > 0:
                btts += p
    tot = home + draw + away
    return {"home": home / tot, "draw": draw / tot, "away": away / tot,
            "o25": o25 / tot, "o15": o15 / tot, "btts": btts / tot}


def league_avgs(rows):
    hp = sum(r["home"]["played"] or 0 for r in rows)
    ap = sum(r["away"]["played"] or 0 for r in rows)
    hgf = sum((r["home"]["goals"]["for"] or 0) for r in rows)
    agf = sum((r["away"]["goals"]["for"] or 0) for r in rows)
    return (hgf / hp if hp else 1.4), (agf / ap if ap else 1.1)


def rate(row, side, key, fallback):
    s = row.get(side) or {}
    p = s.get("played") or 0
    if p == 0:
        return fallback, 0
    return (s["goals"][key] or 0) / p, p


def expected_goals(hrow, arow, avg_h, avg_a, hrec, arec):
    h_att, hp = rate(hrow, "home", "for", avg_h)
    h_def, _ = rate(hrow, "home", "against", avg_a)
    a_att, ap = rate(arow, "away", "for", avg_a)
    a_def, _ = rate(arow, "away", "against", avg_h)
    w = min(1.0, min(hp, ap) / 8.0)  # shrink toward average for small samples
    att_h = 1 + (h_att / avg_h - 1) * w
    def_a = 1 + (a_def / avg_h - 1) * w
    att_a = 1 + (a_att / avg_a - 1) * w
    def_h = 1 + (h_def / avg_a - 1) * w
    lh = avg_h * att_h * def_a
    la = avg_a * att_a * def_h
    if hrec and arec:  # blend 30% recent form
        lh = 0.7 * lh + 0.3 * (hrec["gf"] + arec["ga"]) / 2
        la = 0.7 * la + 0.3 * (arec["gf"] + hrec["ga"]) / 2
    clip = lambda x: max(0.3, min(3.5, x))
    return clip(lh), clip(la)


def candidate_legs(odds, probs, hn, an):
    o1, o12, o5, o8 = (odds.get(k, {}) for k in ("1", "12", "5", "8"))
    c = []

    def add(label, p, odd):
        if odd:
            c.append({"pick": label, "prob": p, "odds": odd})
    add(f"{hn} to win", probs["home"], o1.get("Home"))
    add(f"{an} to win", probs["away"], o1.get("Away"))
    add(f"{hn} or Draw", probs["home"] + probs["draw"], o12.get("Home/Draw"))
    add(f"{an} or Draw", probs["away"] + probs["draw"], o12.get("Draw/Away"))
    add("Over 1.5 goals", probs["o15"], o5.get("Over 1.5"))
    add("Over 2.5 goals", probs["o25"], o5.get("Over 2.5"))
    add("Under 2.5 goals", 1 - probs["o25"], o5.get("Under 2.5"))
    add("Both teams to score", probs["btts"], o8.get("Yes"))
    ok = [x for x in c if LEG_MIN_ODDS <= x["odds"] <= LEG_MAX_ODDS and x["prob"] >= LEG_MIN_PROB]
    return max(ok, key=lambda x: x["prob"] * x["odds"]) if ok else None


BANDS = [("Safe (about 2 odds)", 2.0, 2.9),
         ("Balanced (about 3-4 odds)", 2.9, 3.9),
         ("Bold (about 4-5 odds)", 3.9, 5.0)]


def build_slips(legs):
    pool = sorted(legs, key=lambda l: -(l["prob"] * l["odds"]))[:12]
    slips = []
    for name, lo, hi in BANDS:
        best = None
        for r in (2, 3, 4):
            for combo in itertools.combinations(pool, r):
                tot = math.prod(l["odds"] for l in combo)
                if not (lo <= tot <= hi):
                    continue
                jp = math.prod(l["prob"] for l in combo)
                key = (jp * tot, jp)
                if best is None or key > best[0]:
                    best = (key, combo, tot, jp)
        if best and best[0][0] >= MIN_SLIP_EV:
            slips.append({"band": name, "total_odds": round(best[2], 2),
                          "model_win_prob": round(best[3], 3),
                          "model_edge": round(best[0][0] - 1, 3), "legs": list(best[1])})
    return slips


# ---------------------------------------------------------------- pipeline
def build_analysis(date):
    fixtures = cached(f"fx{date}", 3 * 3600, lambda: af("fixtures", date=date)["response"])
    fx = [f for f in fixtures if f["league"]["id"] in LEAGUES and f["fixture"]["status"]["short"] == "NS"]
    if not fx:
        return {"date": date, "slips": [], "notes": ["No upcoming fixtures found in the covered leagues for this date."]}
    by_league = {}
    for f in fx:
        by_league.setdefault(f["league"]["id"], []).append(f)
    order = [lid for lid in LEAGUES if lid in by_league][:MAX_LEAGUES]

    notes, legs = [], []
    for lid in order:
        lname, code = LEAGUES[lid]
        season = by_league[lid][0]["league"]["season"]
        try:
            rows = cached(f"st{lid}{season}", 12 * 3600, lambda: get_standings(lid, season))
            odds = cached(f"od{lid}{season}{date}", 2 * 3600, lambda: get_odds(lid, season, date))
        except Exception as e:
            notes.append(f"{lname}: skipped ({e})")
            continue
        recent = None
        if code and FD_KEY:
            try:
                recent = cached(f"rc{code}{dt.date.today()}", 6 * 3600, lambda: get_recent(code))
            except Exception as e:
                notes.append(f"{lname}: recent-form data unavailable ({str(e)[:60]})")
        table = {str(r["team"]["id"]): r for r in rows}
        avg_h, avg_a = league_avgs(rows)
        for f in by_league[lid]:
            hid, aid = f["teams"]["home"]["id"], f["teams"]["away"]["id"]
            hn, an = f["teams"]["home"]["name"], f["teams"]["away"]["name"]
            hrow, arow = table.get(str(hid)), table.get(str(aid))
            fodds = odds.get(str(f["fixture"]["id"]))
            if not (hrow and arow and fodds):
                continue
            hrec, arec = match_recent(recent, hn), match_recent(recent, an)
            lh, la = expected_goals(hrow, arow, avg_h, avg_a, hrec, arec)
            probs = match_probs(lh, la)
            leg = candidate_legs(fodds, probs, hn, an)
            if leg:
                leg.update({
                    "match": f"{hn} vs {an}", "league": lname, "kickoff_utc": f["fixture"]["date"],
                    "implied_prob": round(1 / leg["odds"], 3),
                    "expected_goals": f"{lh:.2f}-{la:.2f}",
                    "home_form_last5": hrow.get("form"), "away_form_last5": arow.get("form"),
                    "home_rank": hrow.get("rank"), "away_rank": arow.get("rank"),
                    "recent_home": hrec, "recent_away": arec,
                    "_hid": hid, "_aid": aid})
                leg["prob"] = round(leg["prob"], 3)
                legs.append(leg)
    slips = build_slips(legs)
    used = {id(l) for s in slips for l in s["legs"]}
    for s in slips:  # H2H only for chosen legs (saves requests)
        for l in s["legs"]:
            if "h2h" not in l:
                try:
                    l["h2h"] = cached(f"h2h{l['_hid']}-{l['_aid']}", 7 * 24 * 3600,
                                      lambda l=l: get_h2h(l["_hid"], l["_aid"]))
                except Exception:
                    l["h2h"] = None
            l.pop("_hid", None)
            l.pop("_aid", None)
    if not slips:
        notes.append("No slip reached the value threshold today. Skipping is a valid decision.")
    notes.append("Model: Poisson goal model from league standings (home/away splits) + last-6 results. "
                 "No injury, lineup or news data.")
    return {"date": date, "games_with_odds": len(legs), "slips": slips, "notes": notes}


def fmt_slips(a):
    out = [f"Picks for {a['date']}"]
    for s in a["slips"]:
        out.append(f"\n{s['band']} | total odds {s['total_odds']} | model chance {s['model_win_prob']*100:.0f}%")
        for l in s["legs"]:
            out.append(f"- {l['match']} ({l['league']}): {l['pick']} @ {l['odds']} "
                       f"(model {l['prob']*100:.0f}% vs bookie {l['implied_prob']*100:.0f}%)")
    out += ["\n" + n for n in a.get("notes", [])]
    out.append("\nNo pick is guaranteed. Only stake what you can afford to lose.")
    return "\n".join(out)


# ---------------------------------------------------------------- chat
SYSTEM = (
    "You are a careful football betting analyst inside a phone app. When DATA is provided, use ONLY that data: "
    "never invent stats, injuries, lineups or news. For each slip give a short heading (band, total odds), then each "
    "leg as one line with 1-2 short reasons using the numbers given (form, expected goals, H2H, model probability vs "
    "bookmaker implied probability). Say clearly when a leg is thin or data is limited. If DATA has no slips, say so "
    "and advise skipping. Keep answers compact for a small screen. Always end with one short responsible-gambling line. "
    "For other questions, answer normally and briefly.")
KEYWORDS = ("pick", "slip", "odd", "today", "tomorrow", "tip", "predict", "bet", "analy", "game", "match", "accumulator", "acca")


def diagnose():
    lines = []
    today = (dt.datetime.utcnow() + dt.timedelta(hours=1)).date().isoformat()
    try:
        s = af("status")["response"]
        rq = s.get("requests", {})
        lines.append(f"API-Football: OK (used {rq.get('current')}/{rq.get('limit_day')} requests today)")
        fx = af("fixtures", date=today)["response"]
        cov = [f for f in fx if f["league"]["id"] in LEAGUES]
        lines.append(f"Fixtures today: {len(fx)} total, {len(cov)} in covered leagues")
    except Exception as e:
        lines.append(f"API-Football: PROBLEM - {e}")
    try:
        fd("competitions/PL")
        lines.append("football-data.org: OK")
    except Exception as e:
        lines.append(f"football-data.org: PROBLEM - {e}")
    try:
        llm([{"role": "user", "content": "Say OK"}], max_tokens=5)
        lines.append("AI model (Hugging Face): OK")
    except Exception as e:
        lines.append(f"AI model: PROBLEM - {e}")
    return "\n".join(lines)


def chat(message, history):
    msg = (message or "").strip()
    low = msg.lower()
    if low in ("check", "status", "/check"):
        return diagnose()
    msgs = [{"role": "system", "content": SYSTEM}]
    for h in (history or [])[-6:]:
        c = h.get("content")
        msgs.append({"role": h.get("role", "user"), "content": c if isinstance(c, str) else str(c)})
    analysis = None
    if any(k in low for k in KEYWORDS):
        date = (dt.datetime.utcnow() + dt.timedelta(hours=1)).date()
        if "tomorrow" in low:
            date += dt.timedelta(days=1)
        try:
            analysis = build_analysis(date.isoformat())
        except Exception as e:
            return f"I could not load the match data: {e}\n\nType 'check' to test your connections."
        msgs.append({"role": "user", "content": msg + "\n\nDATA:\n" + json.dumps(analysis, default=str)[:14000]})
    else:
        msgs.append({"role": "user", "content": msg})
    try:
        return llm(msgs)
    except Exception as e:
        if analysis:
            return fmt_slips(analysis) + f"\n\n(AI explanation unavailable: {str(e)[:120]})"
        return f"The AI model is unavailable: {e}\n\nType 'check' to test your connections."


if __name__ == "__main__":
    import gradio as gr
    demo = gr.ChatInterface(
        chat, type="messages", title="Odds 2-5 Assistant",
        description="Ask: 'best 2-5 odds slip today' or 'tomorrow picks'. Type 'check' to test connections.",
        examples=["Best 2-5 odds picks today", "Safe 2 odds slip for tomorrow", "check"])
    demo.launch()
