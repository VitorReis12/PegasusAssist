"""
actions/firebase_water.py — ask the assistant about your own water-monitoring data.

WHAT IT DOES
    "How much water did I use today?", "any leak alerts?", "am I over my monthly
    goal?", "is the sensor online?" — answered from the Firebase Realtime
    Database of your project, for ONE account: the one you log in with.

HOW IT READS
    It signs in with the e-mail and password of your account (Firebase
    Authentication, REST) and reads the database over REST with that account's
    token. So it can see exactly what your app's security rules let that
    account see — never more, because it is not an administrator.

    Every path it reads is built from the signed-in account's own uid. The model
    cannot ask it for a path, a uid or another user: the tool has no such
    parameter.

READ-ONLY
    Nothing is ever written, changed or deleted. There is no code path that
    issues anything but a GET (plus the two sign-in calls).

SETTINGS — config/api_keys.json, under "plugin_config" -> "firebase_water"
    api_key    Web API key   (Firebase console -> Project settings -> General)
    email      the account's e-mail
    password   the account's password
    db_url     https://<project>-default-rtdb.firebaseio.com  (Realtime Database page)
    timezone   optional, default America/Sao_Paulo

    Set them once with memory.config_manager.save_plugin_config("firebase_water", {...}).

WHAT LEAVES THE MACHINE
    Sign-in goes to Google. Reads go to your Firebase database. What the tool
    returns is then part of the conversation, so it passes through the assistant's
    model like anything else you ask it. Nothing is stored by this file.

THE DATA, AS THE APP WRITES IT (and the quirks handled here)
    daily/<uid>/<year>/<month>/<day>   liters. Three shapes exist side by side:
                                       a number (day total), a map hour -> liters,
                                       or a list of 24 hourly values. A day may also
                                       hold only {"goal_l": ...}, which is a goal and
                                       not consumption. Months hold "monthly_goal_l".
    daily/<uid>/consumoHoje|Mes|Anual  cached totals that can be stale; NOT used.
    goals/<uid>                        daily_l, weekly_l, monthly_l, leak_lpm, leak_min
    alerts/<uid>/<id>                  type, severity, message, created_at (ms), read
    user_devices/<uid>/<deviceId>      which devices the account owns
    devices/<deviceId>                 name, location, status
    readings/<uid>/<deviceId>/live     flow_lpm, vol_today_l, battery_pct, valve_open, ts
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from typing import Any, Optional

from core import outcome

NAME = "firebase_water"
_NS = "firebase_water"
_TIMEOUT = 15.0
_META_KEYS = {"goal_l", "monthly_goal_l", "goal"}
_MAX_DEVICES = 10

_lock = threading.Lock()
_sess = {"fp": "", "token": "", "refresh": "", "uid": "", "exp": 0.0}


class _Err(Exception):
    """A failure whose message is safe to say out loud."""


# ─────────────────────────────────────────────────────────────────────────────
#  Settings
# ─────────────────────────────────────────────────────────────────────────────
def _cfg() -> dict:
    try:
        from memory.config_manager import get_plugin_config
        raw = get_plugin_config(_NS)
    except Exception:
        raw = {}
    cfg = {k: str(raw.get(k) or "").strip()
           for k in ("api_key", "email", "password", "db_url", "timezone")}
    url = cfg["db_url"].rstrip("/")
    if url and "://" not in url:
        url = "https://" + url
    cfg["db_url"] = url
    return cfg


def _missing(cfg: dict) -> list[str]:
    return [k for k in ("api_key", "email", "password", "db_url") if not cfg.get(k)]


def _scrub(text: Any, cfg: dict) -> str:
    """An error message with every secret taken out of it."""
    text = " ".join(str(text).split())
    for secret in (_sess.get("token"), _sess.get("refresh"),
                   cfg.get("api_key"), cfg.get("password")):
        if secret and len(secret) > 5:
            text = text.replace(secret, "***")
    return text[:160]


# ─────────────────────────────────────────────────────────────────────────────
#  Sign-in
# ─────────────────────────────────────────────────────────────────────────────
_LOGIN_ERRORS = {
    "EMAIL_NOT_FOUND": "that e-mail has no account",
    "INVALID_PASSWORD": "wrong password",
    "INVALID_LOGIN_CREDENTIALS": "wrong e-mail or password",
    "USER_DISABLED": "the account is disabled",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "too many attempts, try again later",
    "INVALID_EMAIL": "the e-mail is not valid",
}


def _json(r) -> dict:
    try:
        data = r.json()
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def _store(token: str, refresh: str, uid: str, expires) -> None:
    try:
        ttl = int(expires)
    except (TypeError, ValueError):
        ttl = 3600
    _sess.update(token=token, refresh=refresh, uid=uid,
                 exp=time.time() + max(60, ttl - 120))


def _sign_in(cfg: dict) -> None:
    import httpx
    r = httpx.post(
        "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword",
        params={"key": cfg["api_key"]},
        json={"email": cfg["email"], "password": cfg["password"],
              "returnSecureToken": True},
        timeout=_TIMEOUT)
    data = _json(r)
    if r.status_code >= 400:
        code = str((data.get("error") or {}).get("message") or "")
        if "API key" in code:
            raise _Err("Firebase refused the web API key")
        word = code.split(" ")[0]
        raise _Err("login failed: " + _LOGIN_ERRORS.get(word, word.lower() or f"http {r.status_code}"))
    if not data.get("idToken"):
        raise _Err("login failed: no token came back")
    _store(data["idToken"], data.get("refreshToken", ""), data.get("localId", ""),
           data.get("expiresIn", 3600))


def _refresh(cfg: dict) -> bool:
    import httpx
    r = httpx.post("https://securetoken.googleapis.com/v1/token",
                   params={"key": cfg["api_key"]},
                   data={"grant_type": "refresh_token",
                         "refresh_token": _sess["refresh"]},
                   timeout=_TIMEOUT)
    data = _json(r)
    if r.status_code >= 400 or not data.get("id_token"):
        return False
    _store(data["id_token"], data.get("refresh_token") or _sess["refresh"],
           data.get("user_id") or _sess["uid"], data.get("expires_in", 3600))
    return True


def _auth(cfg: dict, force: bool = False) -> tuple[str, str]:
    """(token, uid) of the signed-in account. Signs in once, then refreshes."""
    fp = "|".join((cfg["email"], cfg["api_key"], cfg["password"]))
    with _lock:
        if _sess["fp"] != fp:
            _sess.update(fp=fp, token="", refresh="", uid="", exp=0.0)
        if _sess["token"] and not force and time.time() < _sess["exp"]:
            return _sess["token"], _sess["uid"]
        if not (_sess["refresh"] and _refresh(cfg)):
            _sign_in(cfg)
        if not _sess["uid"]:
            raise _Err("login worked but no account id came back")
        return _sess["token"], _sess["uid"]


# ─────────────────────────────────────────────────────────────────────────────
#  The only way this file talks to the database: a GET
# ─────────────────────────────────────────────────────────────────────────────
def _get(path: str, cfg: dict) -> Any:
    import httpx
    url = f"{cfg['db_url']}/{path.strip('/')}.json"
    r = None
    for attempt in (0, 1):
        token, _uid = _auth(cfg, force=bool(attempt))
        r = httpx.get(url, params={"auth": token}, timeout=_TIMEOUT)
        if r.status_code == 401 and attempt == 0:
            continue                       # maybe an expired token: sign in again once
        break
    if r.status_code in (401, 403):
        raise _Err("the database refused the read: its security rules do not "
                   "let this account read that data")
    if r.status_code == 404:
        raise _Err("database address not found: check db_url")
    if r.status_code >= 400:
        raise _Err(f"database error {r.status_code}")
    try:
        return r.json()
    except ValueError:
        raise _Err("the database sent something unreadable")


# ─────────────────────────────────────────────────────────────────────────────
#  Reading the app's data
# ─────────────────────────────────────────────────────────────────────────────
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _f(v) -> Optional[float]:
    try:
        return float(v) if v is not None and not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None


def _l(x: float) -> str:
    return f"{x:.1f} L"


def _day_total(node) -> Optional[float]:
    """Liters in one day, from any of the three shapes. None = no consumption data
    (a day holding only a goal counts as no data)."""
    if _num(node):
        return float(node)
    if isinstance(node, list):
        vals = [v for v in node if _num(v)]
    elif isinstance(node, dict):
        vals = [v for k, v in node.items() if k not in _META_KEYS and _num(v)]
    else:
        return None
    return float(sum(vals)) if vals else None


def _peak_hour(node) -> Optional[str]:
    if isinstance(node, list):
        items = [(f"{i:02d}", v) for i, v in enumerate(node) if _num(v)]
    elif isinstance(node, dict):
        items = [(str(k), v) for k, v in node.items()
                 if k not in _META_KEYS and str(k).isdigit() and _num(v)]
    else:
        return None
    if not items:
        return None
    k, v = max(items, key=lambda kv: kv[1])
    return f"{k}h ({v:.1f} L)"


def _tz(cfg: dict):
    name = cfg.get("timezone") or "America/Sao_Paulo"
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:
        return dt.timezone(dt.timedelta(hours=-3))


def _month_end(y: int, m: int) -> dt.date:
    nxt = dt.date(y + (m == 12), (m % 12) + 1, 1)
    return nxt - dt.timedelta(days=1)


def _range(period: str, date_str: str, today: dt.date):
    """(start, end, label, kind) for what the user asked."""
    date_str = (date_str or "").strip()
    if date_str:
        parts = date_str.split("-")
        try:
            if len(parts) == 3:
                d = dt.date(int(parts[0]), int(parts[1]), int(parts[2]))
                return d, d, d.isoformat(), "day"
            if len(parts) == 2:
                y, m = int(parts[0]), int(parts[1])
                return dt.date(y, m, 1), _month_end(y, m), f"{y}-{m:02d}", "month"
            if len(parts) == 1 and len(parts[0]) == 4:
                y = int(parts[0])
                return dt.date(y, 1, 1), dt.date(y, 12, 31), str(y), "year"
        except ValueError:
            pass
        raise _Err("the date must be YYYY-MM-DD, YYYY-MM or YYYY")

    p = (period or "today").strip().lower()
    if p == "today":
        return today, today, today.isoformat(), "day"
    if p == "yesterday":
        y = today - dt.timedelta(days=1)
        return y, y, y.isoformat(), "day"
    if p == "week":
        return today - dt.timedelta(days=6), today, "last 7 days", "week"
    if p == "month":
        return today.replace(day=1), today, f"{today:%Y-%m} so far", "month"
    if p == "last_month":
        last = today.replace(day=1) - dt.timedelta(days=1)
        return last.replace(day=1), last, f"{last:%Y-%m}", "month"
    if p == "year":
        return dt.date(today.year, 1, 1), today, f"{today.year} so far", "year"
    raise _Err("the period must be today, yesterday, week, month, last_month or year")


def _collect(uid: str, start: dt.date, end: dt.date, cfg: dict) -> dict:
    """{date: liters} for every day in [start, end] that has data. One request
    per month touched."""
    out: dict = {}
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        node = _get(f"daily/{uid}/{y}/{m:02d}", cfg)
        if isinstance(node, list):           # Firebase turns dense numeric keys into a list
            node = {str(i): v for i, v in enumerate(node) if v is not None}
        if isinstance(node, dict):
            for k, v in node.items():
                if not str(k).isdigit():
                    continue                 # monthly_goal_l and friends
                try:
                    d = dt.date(y, m, int(k))
                except ValueError:
                    continue
                if start <= d <= end:
                    total = _day_total(v)
                    if total is not None:
                        out[d] = total
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def _goals(uid: str, cfg: dict) -> dict:
    g = _get(f"goals/{uid}", cfg)
    return g if isinstance(g, dict) else {}


def _age(ts_ms, now: dt.datetime) -> str:
    try:
        secs = now.timestamp() - float(ts_ms) / 1000.0
    except (TypeError, ValueError):
        return "unknown"
    if secs < 0:
        return "timestamp is in the future"
    if secs < 90:
        return "just now"
    if secs < 5400:
        return f"{int(secs / 60)} min ago"
    if secs < 172800:
        return f"{int(secs / 3600)} h ago"
    return f"{int(secs / 86400)} days ago"


def _when(ms, tz) -> str:
    try:
        return dt.datetime.fromtimestamp(float(ms) / 1000.0, tz).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return "?"


def _devices(uid: str, cfg: dict) -> list[dict]:
    ids = _get(f"user_devices/{uid}", cfg)
    ids = list(ids)[:_MAX_DEVICES] if isinstance(ids, dict) else []
    now = dt.datetime.now(_tz(cfg))
    out = []
    for did in ids:
        try:
            info = _get(f"devices/{did}", cfg)
        except _Err:
            info = None
        try:
            live = _get(f"readings/{uid}/{did}/live", cfg)
        except _Err:
            live = None
        info = info if isinstance(info, dict) else {}
        live = live if isinstance(live, dict) else {}
        st = info.get("status")
        if isinstance(st, dict):
            online = st.get("online")
        elif isinstance(st, str):
            online = (st.lower() == "online")
        else:
            online = None
        out.append({
            "name": str(info.get("name") or did),
            "location": str(info.get("location") or ""),
            "online": online,
            "battery": live.get("battery_pct", (st or {}).get("battery_pct") if isinstance(st, dict) else None),
            "flow": _f(live.get("flow_lpm")),
            "vol_today": _f(live.get("vol_today_l")),
            "valve": live.get("valve_open"),
            "age": _age(live.get("ts"), now) if live.get("ts") else "no live reading",
        })
    return out


def _dev_text(devs: list[dict]) -> str:
    if not devs:
        return "no devices linked to this account"
    lines = []
    for d in devs:
        bits = []
        if d["vol_today"] is not None:
            bits.append(f"today {d['vol_today']:.1f} L")
        if d["flow"] is not None:
            bits.append(f"flow {d['flow']:.2f} L/min")
        if d["valve"] is not None:
            bits.append("valve open" if d["valve"] else "valve closed")
        if d["battery"] is not None:
            bits.append(f"battery {d['battery']}%")
        if d["online"] is not None:
            bits.append("online" if d["online"] else "offline")
        bits.append(f"last reading {d['age']}")
        where = f" ({d['location']})" if d["location"] else ""
        lines.append(f"{d['name']}{where}: " + ", ".join(bits))
    return "\n".join(lines)


def _alert_rows(uid: str, cfg: dict) -> list[dict]:
    data = _get(f"alerts/{uid}", cfg)
    rows = []
    if isinstance(data, dict):
        for a in data.values():
            if isinstance(a, dict) and a.get("message"):
                rows.append(a)
    rows.sort(key=lambda a: _f(a.get("created_at")) or 0, reverse=True)
    return rows


def _alert_line(a: dict, tz) -> str:
    flags = []
    if not a.get("read"):
        flags.append("unread")
    if a.get("resolved_at"):
        flags.append("resolved")
    tail = f" ({', '.join(flags)})" if flags else ""
    return (f"{_when(a.get('created_at'), tz)} [{a.get('severity', '?')}] "
            f"{a.get('type', '?')} - {a.get('message')}{tail}")


# ─────────────────────────────────────────────────────────────────────────────
#  The actions
# ─────────────────────────────────────────────────────────────────────────────
def _consumption(uid: str, cfg: dict, params: dict) -> str:
    today = dt.datetime.now(_tz(cfg)).date()
    start, end, label, kind = _range(str(params.get("period") or ""),
                                     str(params.get("date") or ""), today)
    goals = _goals(uid, cfg)
    daily_goal = _f(goals.get("daily_l") or goals.get("daily"))
    f: dict = {"period": label}

    if start == end:
        node = _get(f"daily/{uid}/{start.year}/{start.month:02d}/{start.day:02d}", cfg)
        total = _day_total(node)
        f["total_l"] = _l(total) if total is not None else "no daily record for this day"
        peak = _peak_hour(node)
        if peak:
            f["busiest_hour"] = peak
        if total is not None and daily_goal:
            f["daily_goal_l"] = _l(daily_goal)
            f["percent_of_goal"] = f"{total / daily_goal * 100:.0f}%"
        if start == today:
            f["live_readings"] = outcome.untrusted(NAME, _dev_text(_devices(uid, cfg)))
        return outcome.done(NAME, **f)

    days = _collect(uid, start, end, cfg)
    span = (end - start).days + 1
    f["days_in_period"] = str(span)
    if not days:
        f["total_l"] = "no data recorded in this period"
        return outcome.done(NAME, **f)

    total = sum(days.values())
    n = len(days)
    hi = max(days.items(), key=lambda kv: kv[1])
    lo = min(days.items(), key=lambda kv: kv[1])
    f["days_with_data"] = str(n)
    f["total_l"] = _l(total)
    f["average_per_day_l"] = _l(total / n)
    f["highest_day"] = f"{hi[0].isoformat()} ({_l(hi[1])})"
    f["lowest_day"] = f"{lo[0].isoformat()} ({_l(lo[1])})"
    if span <= 31:
        f["by_day"] = "; ".join(f"{d:%d/%m} {v:.1f}" for d, v in sorted(days.items()))
    else:
        months: dict = {}
        for d, v in days.items():
            months[(d.year, d.month)] = months.get((d.year, d.month), 0.0) + v
        f["by_month"] = "; ".join(f"{y}-{m:02d} {v:.1f}" for (y, m), v in sorted(months.items()))
    if daily_goal:
        f["daily_goal_l"] = _l(daily_goal)
        f["days_over_daily_goal"] = str(sum(1 for v in days.values() if v > daily_goal))
    for k_kind, key, name in (("week", "weekly_l", "weekly"), ("month", "monthly_l", "monthly")):
        goal = _f(goals.get(key))
        if kind == k_kind and goal:
            f[f"{name}_goal_l"] = _l(goal)
            f[f"percent_of_{name}_goal"] = f"{total / goal * 100:.0f}%"
    f["note"] = "the average counts only days that have a record"
    return outcome.done(NAME, **f)


def _alerts(uid: str, cfg: dict, params: dict) -> str:
    rows = _alert_rows(uid, cfg)
    unread = [a for a in rows if not a.get("read")]
    only_unread = params.get("unread_only")
    only_unread = only_unread if isinstance(only_unread, bool) else str(only_unread).lower() in ("true", "1", "yes")
    try:
        limit = max(1, min(20, int(params.get("limit") or 5)))
    except (TypeError, ValueError):
        limit = 5
    pool = unread if only_unread else rows
    tz = _tz(cfg)
    f = {"total_alerts": str(len(rows)), "unread": str(len(unread))}
    if not pool:
        f["alerts"] = "none" if not only_unread else "no unread alerts"
        return outcome.done(NAME, **f)
    f["alerts"] = outcome.untrusted(NAME, "\n".join(_alert_line(a, tz) for a in pool[:limit]))
    return outcome.done(NAME, **f)


def _goals_action(uid: str, cfg: dict) -> str:
    g = _goals(uid, cfg)
    if not g:
        return outcome.done(NAME, goals="no goals saved for this account")
    f = {}
    for key, name in (("daily_l", "daily_l"), ("weekly_l", "weekly_l"),
                      ("monthly_l", "monthly_l"), ("leak_lpm", "leak_flow_lpm"),
                      ("leak_min", "leak_minutes")):
        if _f(g.get(key)) is not None:
            f[name] = str(g[key])
    custom = g.get("custom")
    if isinstance(custom, dict) and custom:
        lines = [f"{c.get('name', '?')}: {c.get('target_l', '?')} L ({c.get('period', '?')})"
                 for c in custom.values() if isinstance(c, dict)]
        if lines:
            f["custom_goals"] = outcome.untrusted(NAME, "\n".join(lines))
    return outcome.done(NAME, **(f or {"goals": "no readable goals"}))


def _summary(uid: str, cfg: dict) -> str:
    today = dt.datetime.now(_tz(cfg)).date()
    goals = _goals(uid, cfg)
    daily_goal = _f(goals.get("daily_l") or goals.get("daily"))
    monthly_goal = _f(goals.get("monthly_l"))
    f: dict = {"date": today.isoformat()}

    node = _get(f"daily/{uid}/{today.year}/{today.month:02d}/{today.day:02d}", cfg)
    t = _day_total(node)
    f["today_l"] = _l(t) if t is not None else "no daily record yet"
    if t is not None and daily_goal:
        f["percent_of_daily_goal"] = f"{t / daily_goal * 100:.0f}%"

    month = _collect(uid, today.replace(day=1), today, cfg)
    if month:
        mt = sum(month.values())
        f["month_to_date_l"] = _l(mt)
        f["days_with_data_this_month"] = str(len(month))
        if monthly_goal:
            f["percent_of_monthly_goal"] = f"{mt / monthly_goal * 100:.0f}%"
    else:
        f["month_to_date_l"] = "no data recorded this month"

    f["devices"] = outcome.untrusted(NAME, _dev_text(_devices(uid, cfg)))

    rows = _alert_rows(uid, cfg)
    unread = [a for a in rows if not a.get("read")]
    f["unread_alerts"] = str(len(unread))
    if unread:
        tz = _tz(cfg)
        f["latest_unread"] = outcome.untrusted(
            NAME, "\n".join(_alert_line(a, tz) for a in unread[:3]))
    return outcome.done(NAME, **f)


def _status(cfg: dict) -> str:
    miss = _missing(cfg)
    if miss:
        return outcome.done(NAME, configured="no", missing=", ".join(miss),
                            how="save them with save_plugin_config('firebase_water', {...})")
    _token, uid = _auth(cfg)
    ids = _get(f"user_devices/{uid}", cfg)
    return outcome.done(NAME, configured="yes", logged_in="yes",
                        devices=str(len(ids) if isinstance(ids, dict) else 0))


def firebase_water(parameters: dict, player=None) -> str:
    cfg = _cfg()
    params = parameters or {}
    action = str(params.get("action") or "").strip().lower()
    if not action:
        action = "consumption" if (params.get("period") or params.get("date")) else "summary"

    if action != "status" and _missing(cfg):
        return outcome.failed(NAME, "not configured yet", missing=", ".join(_missing(cfg)),
                              how="the user saves them with save_plugin_config('firebase_water', {...})")
    try:
        if action == "status":
            return _status(cfg)
        _token, uid = _auth(cfg)
        if action == "summary":
            return _summary(uid, cfg)
        if action == "consumption":
            return _consumption(uid, cfg, params)
        if action == "alerts":
            return _alerts(uid, cfg, params)
        if action == "goals":
            return _goals_action(uid, cfg)
        if action == "devices":
            return outcome.done(NAME, devices=outcome.untrusted(NAME, _dev_text(_devices(uid, cfg))))
        return outcome.failed(NAME, f"unknown action '{action}'",
                              available="summary, consumption, alerts, goals, devices, status")
    except _Err as e:
        return outcome.failed(NAME, _scrub(e, cfg))
    except Exception as e:                                   # noqa: BLE001
        return outcome.failed(NAME, _scrub(f"{type(e).__name__}: {e}", cfg))


TOOL = {
    "name": "firebase_water",
    "description": (
        "Read the user's OWN water-monitoring data from their Firebase project: how much "
        "water they used (today, yesterday, this week, this month, a given day, month or "
        "year), their alerts (leaks, goal exceeded, low battery, abnormal flow), their "
        "consumption goals, and the state of their sensors (online, battery, valve, live "
        "flow). Use it whenever the user asks about their consumption, their water bill "
        "numbers, their alerts, their goals or their sensors — e.g. 'quanto gastei hoje', "
        "'how much water did I use this month', 'tem algum alerta de vazamento', 'o sensor "
        "está online'. Read-only, and only for the signed-in account: there is no way to "
        "ask for another user. action: 'summary' (default when no period is given: today, "
        "month so far, devices, unread alerts), 'consumption' (with `period` or `date`), "
        "'alerts', 'goals', 'devices', 'status' (is it set up and logged in). `period`: "
        "today | yesterday | week | month | last_month | year. `date`: YYYY-MM-DD, "
        "YYYY-MM or YYYY, instead of period. Liters are the unit. A day with no record "
        "means no data was stored for it, not zero consumption. Not for general web "
        "questions."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {"type": "STRING",
                       "description": "summary | consumption | alerts | goals | devices | status"},
            "period": {"type": "STRING",
                       "description": "today | yesterday | week | month | last_month | year"},
            "date": {"type": "STRING",
                     "description": "A specific day (YYYY-MM-DD), month (YYYY-MM) or year (YYYY)."},
            "unread_only": {"type": "BOOLEAN",
                            "description": "For action 'alerts': only the unread ones."},
            "limit": {"type": "INTEGER",
                      "description": "For action 'alerts': how many to list (default 5, max 20)."},
        },
        "required": [],
    },
    "handler": firebase_water,
    "tier": "extra",
    "brief": "Reads the user's own water consumption, alerts, goals and sensors from Firebase "
             "(read-only).",
}
