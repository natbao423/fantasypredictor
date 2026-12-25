#!/usr/bin/env python3
"""
Fantasy Model as a web app that runs on your own computer.

Start it by double-clicking "Fantasy Model.app" (or: python app.py --open).
It opens http://127.0.0.1:8765 in your browser. Nothing is reachable from other computers.
Every run is the same fantasy_model.py command you could type in Terminal; results are the
same HTML reports, saved in output/.
"""
import argparse
import datetime as dt
import html
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import fantasy_model as fm

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "fantasy_model.py")
CFG_PATH = os.path.join(HERE, "config.json")
PORT_FILE = os.path.join(HERE, ".app_port")
TOKEN = secrets.token_urlsafe(16)      # every form carries this, so other websites can't submit to the app
TMP = tempfile.mkdtemp(prefix="fantasy_app_")
IDLE_HOURS = 4                         # the app quits itself after this long with no use
JOBS, PENDING_LOGIN = {}, {}
STATE = {"last_seen": time.time(), "port": None, "server": None}
# Open tabs send a heartbeat; when the last tab closes (and no job is running), the app quits.
TABS = {}                                # tab id -> time.monotonic() of its last heartbeat
TAB_STATE = {"ever": False, "last_event": time.monotonic()}
TAB_TIMEOUT = 150                        # seconds without a heartbeat before a tab counts as closed
TAB_GRACE = 8                            # wait this long after a page closes (moving between pages reopens it)
E = html.escape

CSS = fm.REPORT_CSS + (
    ".nav{display:flex;gap:16px;align-items:center;font-size:13px;margin-bottom:6px}.nav a{color:#3366cc;text-decoration:none}"
    ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin-top:14px}"
    ".card{border:1px solid #e3e3e3;border-radius:10px;padding:14px 16px}.card h2{margin:0 0 8px;border:0;font-size:16px}"
    "label{display:block;font-size:12px;color:#555;margin-top:8px}"
    "input[type=text],input[type=number],textarea{width:100%;box-sizing:border-box;padding:6px 8px;border:1px solid #ccc;border-radius:6px;font-size:13px}"
    "textarea{font-family:ui-monospace,Menlo,monospace;font-size:12px}"
    "button{margin-top:10px;padding:6px 14px;border:0;border-radius:6px;background:#5B8DEF;color:#fff;font-size:13px;cursor:pointer}"
    "button.alt{background:#eef1f6;color:#1d1d1f}.hint{font-size:11.5px;color:#777;margin:4px 0 0}"
    ".msg{background:#fff6e5;border:1px solid #f3d38a;border-radius:8px;padding:8px 12px;margin:10px 0}"
    ".ok{background:#eaf7ee;border-color:#9fd5ad}ul.files{padding-left:18px;font-size:13px}ul.files li{margin:3px 0}"
    "pre.log{background:#f5f6f8;padding:10px;border-radius:6px;max-height:380px;overflow:auto;font-size:12px}"
    "button.kill{background:#d93025;color:#fff;margin:0 0 0 8px;padding:4px 12px}button.kill:hover{background:#b3261e}"
    ".running{display:flex;align-items:center;gap:6px;margin:4px 0}")

NAV_CSS = ".nav{display:flex;gap:16px;align-items:center;font-size:13px;margin-bottom:6px}.nav a{color:#3366cc;text-decoration:none}"
NAV = ("<div class='nav'><a href='/'>← Home</a><a href='/live'>Live</a><a href='/outlook'>Outlook</a>"
       "<a href='/tradefinder'>Trade finder</a><a href='/settings'>Injury notes &amp; settings</a>"
       "<a href='/login'>ESPN login</a></div>")


# ----------------------------------------------------------------------------- helpers
def read_cfg():
    raw = {}
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH) as f:
            raw = json.load(f)
    return raw


def output_dir():
    out = read_cfg().get("output_dir", "output")
    return out if os.path.isabs(out) else os.path.join(HERE, out)


HEARTBEAT = ("<script>(function(){var k='fm_tab',id=sessionStorage.getItem(k);"
             "if(!id){id=Math.random().toString(36).slice(2);sessionStorage.setItem(k,id);}"
             "var q='?tab='+id+'&t=" + TOKEN + "';"
             "function hb(){fetch('/hb'+q,{cache:'no-store'}).catch(function(){});}"
             "hb();setInterval(hb,15000);"
             "document.addEventListener('visibilitychange',function(){if(!document.hidden)hb();});"
             "addEventListener('pageshow',hb);"
             "addEventListener('pagehide',function(){try{navigator.sendBeacon('/bye'+q);}catch(e){}});})();</script>")


def page(title, body, nav=True, heartbeat=True):
    return (f"<html><head><meta charset='utf-8'><title>{E(title)}</title><style>{CSS}</style></head>"
            f"<body>{HEARTBEAT if heartbeat else ''}{NAV if nav else ''}{body}</body></html>")


def form(action, inner, button, cls=""):
    return (f"<form method='post' action='{action}'><input type='hidden' name='token' value='{TOKEN}'>"
            f"{inner}<button class='{cls}'>{E(button)}</button></form>")


def field(name, label, placeholder="", kind="text", value=""):
    return (f"<label>{E(label)}</label><input type='{kind}' name='{name}' placeholder='{E(placeholder)}' "
            f"value='{E(str(value))}'>")


_TEAMS = {"key": None, "teams": []}


def league_teams():
    """[(team number, name, record)] for the league, fetched from ESPN once per app start."""
    cfg = dict(fm.DEFAULT_CONFIG, **read_cfg())
    key = (cfg["league_id"], cfg["season"], cfg.get("espn_s2", "")[:12])
    if _TEAMS["key"] == key and _TEAMS["teams"]:
        return _TEAMS["teams"]
    data = None
    try:
        if os.environ.get("FM_OFFLINE"):  # testing
            with open(os.path.join(os.environ["FM_OFFLINE"], "league.json")) as f:
                data = json.load(f)
        elif cfg.get("espn_s2") and cfg.get("swid"):
            import requests
            url = (f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{cfg['season']}"
                   f"/segments/0/leagues/{cfg['league_id']}")
            r = requests.get(url, params={"view": "mTeam"}, timeout=15,
                             cookies={"espn_s2": cfg["espn_s2"], "SWID": cfg["swid"]})
            if r.status_code == 200:
                data = r.json()
    except Exception:  # noqa: BLE001
        data = None
    teams = []
    for t in (data or {}).get("teams", []):
        rec = (t.get("record") or {}).get("overall") or {}
        name = t.get("name") or (t.get("location", "") + " " + t.get("nickname", "")).strip() or f"Team {t['id']}"
        teams.append((t["id"], name, f"{rec.get('wins', 0)}-{rec.get('losses', 0)}" if rec else ""))
    teams.sort(key=lambda x: x[0])
    _TEAMS.update(key=key, teams=teams)
    return teams


def team_name(tid):
    return next((n for i, n, _ in league_teams() if i == tid), f"Team {tid}")


def split_list(text):
    return [x.strip() for x in (text or "").split(",") if x.strip()]


# ----------------------------------------------------------------------------- trade finder page
_ROSTERS = {"t": 0, "data": None}
TB_LABEL = {"ON_THE_BLOCK": "likely to trade", "UNTOUCHABLE": "not likely to trade"}


def league_rosters():
    """{team id: [(name, avg points, injury status, trade-block mark)]} from ESPN, cached for 3 minutes."""
    if _ROSTERS["data"] is not None and time.time() - _ROSTERS["t"] < 180:
        return _ROSTERS["data"]
    cfg = dict(fm.DEFAULT_CONFIG, **read_cfg())
    data = None
    try:
        if os.environ.get("FM_OFFLINE"):
            with open(os.path.join(os.environ["FM_OFFLINE"], "league.json")) as f:
                data = json.load(f)
        elif cfg.get("espn_s2") and cfg.get("swid"):
            import requests
            url = (f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{cfg['season']}"
                   f"/segments/0/leagues/{cfg['league_id']}")
            r = requests.get(url, params=[("view", "mTeam"), ("view", "mRoster")], timeout=20,
                             cookies={"espn_s2": cfg["espn_s2"], "SWID": cfg["swid"]})
            if r.status_code == 200:
                data = r.json()
    except Exception:  # noqa: BLE001
        data = None
    out = {}
    for t in (data or {}).get("teams", []):
        block = (t.get("tradeBlock") or {}).get("players") or {}
        rows = []
        for e in (t.get("roster") or {}).get("entries", []):
            pl = ((e.get("playerPoolEntry") or {}).get("player") or {})
            avg = None
            for st in pl.get("stats") or []:
                if st.get("statSourceId") == 0 and st.get("statSplitTypeId") == 0 and st.get("seasonId") == cfg["season"]:
                    avg = st.get("appliedAverage")
            name = pl.get("fullName") or f"Player {e.get('playerId')}"
            rows.append((name, avg, pl.get("injuryStatus") or "", TB_LABEL.get(block.get(str(e.get("playerId"))), ""),
                         bool((e.get("playerPoolEntry") or {}).get("tradeLocked"))))
        rows.sort(key=lambda r: -(r[1] or 0))
        out[t["id"]] = rows
    if out:
        _ROSTERS.update(t=time.time(), data=out)
    return out


def known_player_names():
    """Sorted unique player names from latest local snapshot + cached rosters, for instant autocomplete."""
    names = set()
    try:
        snaps = sorted(
            (os.path.join(fm.SNAPSHOT_DIR, f) for f in os.listdir(fm.SNAPSHOT_DIR) if f.endswith(".json")),
            key=os.path.getmtime, reverse=True
        ) if os.path.isdir(fm.SNAPSHOT_DIR) else []
        if snaps:
            doc = json.load(open(snaps[0]))
            for p in ((doc.get("latest") or doc.get("first") or {}).get("players") or {}).values():
                if p.get("name"):
                    names.add(p["name"])
    except Exception:  # noqa: BLE001
        pass
    for rows in (league_rosters() or {}).values():
        for r in rows:
            if r and r[0]:
                names.add(r[0])
    return sorted(names)


def player_switcher_bar(doc):
    """Build an inline dropdown player-switcher bar for player profile pages."""
    cur = ""
    groups = []
    m_json = re.search(r"<script[^>]+id=['\"]fm-player-roster['\"][^>]*>(.*?)</script>", doc, re.S)
    if m_json:
        try:
            payload = json.loads(m_json.group(1).replace("<\\/", "</"))
            cur = payload.get("current") or ""
            groups = payload.get("groups") or []
        except ValueError:
            groups = []
    if not cur:
        m_h1 = re.search(r"<h1[^>]*data-player=['\"]([^'\"]+)['\"]", doc) or re.search(r"<h1[^>]*>([^<]+)</h1>", doc)
        if m_h1:
            cur = html.unescape(m_h1.group(1)).strip()
    if not groups:
        cfg = dict(fm.DEFAULT_CONFIG, **read_cfg())
        my = cfg["team_id"]
        rosters = league_rosters() or {}
        mine_rows = rosters.get(my, [])
        mine_set = {r[0] for r in mine_rows if r and r[0]}
        other_names = sorted({r[0] for tid, rows in rosters.items() if tid != my for r in rows if r and r[0]} - mine_set)
        other_set = set(other_names)
        fa_names = [n for n in known_player_names() if n not in mine_set and n not in other_set]
        if mine_rows:
            groups.append({"label": "Your team", "items": [{"name": r[0], "label": r[0]} for r in mine_rows if r and r[0]]})
        if other_names:
            groups.append({"label": "Other rostered players", "items": [{"name": n, "label": n} for n in other_names]})
        if fa_names:
            groups.append({"label": "All other players", "items": [{"name": n, "label": n} for n in fa_names]})
    if not groups:
        return ""
    opts = []
    found_cur = False
    for g in groups:
        items = g.get("items") or []
        if not items:
            continue
        inner = []
        for it in items:
            nm = it["name"]
            sel = " selected" if nm == cur else ""
            if sel:
                found_cur = True
            inner.append(f"<option value='{E(nm)}'{sel}>{E(it.get('label') or nm)}</option>")
        opts.append(f"<optgroup label='{E(g['label'])}'>{''.join(inner)}</optgroup>")
    if cur and not found_cur:
        opts.insert(0, f"<option value='{E(cur)}' selected>{E(cur)}</option>")
    return (
        "<style>"
        ".pswitch{display:flex;flex-wrap:wrap;gap:8px;align-items:center;background:#f5f6f8;"
        "border:1px solid #e5e7eb;border-radius:10px;padding:10px 14px;margin:0 0 18px;font-size:13px}"
        ".pswitch label{font-weight:600;color:#1d1d1f;margin:0}"
        ".pswitch input{padding:6px 9px;border:1px solid #d1d5db;border-radius:6px;font-size:13px;width:165px;background:#fff}"
        ".pswitch select{padding:6px 9px;border:1px solid #d1d5db;border-radius:6px;font-size:13px;min-width:260px;max-width:420px;background:#fff}"
        ".pswitch button{background:#1d1d1f;color:#fff;border:0;border-radius:6px;padding:6px 13px;font-size:13px;cursor:pointer}"
        "</style>"
        f"<form class='pswitch' method='post' action='/run'>"
        f"<input type='hidden' name='token' value='{TOKEN}'>"
        "<input type='hidden' name='action' value='player'>"
        "<label for='fm-player-select'>Switch player:</label>"
        "<input id='fm-player-filter' type='text' placeholder='Filter list...' autocomplete='off'>"
        f"<select id='fm-player-select' name='name' onchange='if(this.value)this.form.submit()'>{''.join(opts)}</select>"
        "<button type='submit'>View</button>"
        "</form>"
        "<script>(function(){"
        "var inp=document.getElementById('fm-player-filter'),sel=document.getElementById('fm-player-select');"
        "if(!inp||!sel)return;"
        "var all=Array.from(sel.children).map(function(n){return n.cloneNode(true);});"
        "inp.addEventListener('input',function(){"
        "var q=inp.value.trim().toLowerCase(),cur=sel.value;sel.innerHTML='';"
        "all.forEach(function(node){"
        "if(node.tagName==='OPTGROUP'){"
        "var g=document.createElement('optgroup');g.label=node.label;"
        "Array.from(node.children).forEach(function(o){"
        "if(!q||o.textContent.toLowerCase().indexOf(q)>=0){var c=o.cloneNode(true);if(c.value===cur)c.selected=true;g.appendChild(c);}});"
        "if(g.children.length)sel.appendChild(g);"
        "}else if(!q||node.textContent.toLowerCase().indexOf(q)>=0){"
        "var c=node.cloneNode(true);if(c.value===cur)c.selected=true;sel.appendChild(c);}});"
        "});"
        "inp.addEventListener('keydown',function(e){if(e.key==='Enter'){e.preventDefault();if(sel.value)sel.form.submit();}});"
        "})();</script>"
    )


def tradefinder_page(team, msg=""):
    teams = league_teams()
    my = dict(fm.DEFAULT_CONFIG, **read_cfg())["team_id"]
    rosters = league_rosters()
    opts = "".join(f"<option value='{i}' {'selected' if i == team else ''}>{E(n)}{' (you)' if i == my else ''}</option>"
                   for i, n, _ in teams)
    pick = (f"<form method='get' action='/tradefinder'><label>Team</label><select name='team' onchange='this.form.submit()' "
            f"style='padding:6px 8px;border:1px solid #ccc;border-radius:6px;font-size:13px'>{opts}</select></form>")
    rows = rosters.get(team, [])
    if not rows:
        boxes = "<p class='hint'>Couldn't load this team's roster from ESPN. Check that you're signed in (Settings).</p>"
    else:
        boxes = "<table class='dt'><thead><tr><th></th><th>Player</th><th>Avg pts</th><th>Status</th><th>Owner's mark</th></tr></thead><tbody>"
        for name, avg, inj, mark, locked in rows:
            dis = " disabled" if locked else ""
            boxes += (f"<tr><td><input type='checkbox' name='give' value='{E(name)}'{dis}></td><td>{E(name)}</td>"
                      f"<td>{'' if avg is None else f'{avg:.1f}'}</td>"
                      f"<td>{E(inj.lower().replace('_', ' ') if inj not in ('ACTIVE', '') else '')}{' (in a pending trade)' if locked else ''}</td>"
                      f"<td>{E(mark)}</td></tr>")
        boxes += "</tbody></table>"
    sel = lambda name, opts_: (f"<select name='{name}' style='padding:5px 8px;border:1px solid #ccc;border-radius:6px'>"
                               + "".join(f"<option value='{v}'>{E(t)}</option>" for v, t in opts_) + "</select>")
    form_html = (f"<form method='post' action='/run'><input type='hidden' name='token' value='{TOKEN}'>"
                 f"<input type='hidden' name='action' value='tradefinder'><input type='hidden' name='team' value='{team}'>"
                 + boxes
                 + "<p style='margin-top:12px'><label>Playoff games count </label>"
                 + sel("pw", [("1.5", "1.5× (default)"), ("1", "the same as other games"), ("2", "2×")])
                 + " &nbsp; <label>Players back </label>"
                 + sel("size", [
                     ("1", "one fewer to one more than you give (default)"),
                     ("exact:1", "exactly 1 player back"),
                     ("exact:2", "exactly 2 players back"),
                     ("exact:3", "exactly 3 players back"),
                     ("exact:4", "exactly 4 players back"),
                     ("2", "up to two more than you give"),
                 ])
                 + "</p><p style='margin-top:8px'><label>Min excess >30 FPPG ratio </label>"
                 + sel("ex_ratio", [("", "any (no filter)"), ("1.0", "≥ 1.00× (fair)"), ("1.15", "≥ 1.15× (veto-safe)"), ("1.25", "≥ 1.25×")])
                 + " &nbsp; <label>Opponent streaming spots left </label>"
                 + sel("opp_stream", [("", "any"), ("1", "≥ 1 spot"), ("2", "≥ 2 spots"), ("3", "≥ 3 spots")])
                 + "</p><button type='submit'>Find fair offers</button></form>")
    body = (f"<h1>Trade finder</h1>{msg}<p class='hint'>Tick the players this team would trade. The finder scores every "
            "package each other team could send back, counting replacement level, the drops or open spots an uneven "
            "trade creates, superstars (projected over 40) costing extra unless one comes back, owners' trade-block "
            "marks, and how fair it looks to the rest of the league.</p>"
            + pick + form_html)
    return page("Trade finder", body)


def outlook_page(team, msg=""):
    teams = league_teams()
    my = dict(fm.DEFAULT_CONFIG, **read_cfg())["team_id"]
    opts = "".join(f"<option value='{i}' {'selected' if i == team else ''}>{E(n)}{' (you)' if i == my else ''}</option>"
                   for i, n, _ in teams)
    team_sel = (f"<label>Team</label><select name='team' style='padding:6px 8px;border:1px solid #ccc;border-radius:6px'>{opts}</select>"
                if teams else f"<input type='hidden' name='team' value='{team}'>")
    sims_sel = ("<label style='margin-left:12px'>Simulations</label>"
                "<select name='sims' style='padding:6px 8px;border:1px solid #ccc;border-radius:6px'>"
                "<option value='3000'>3,000 (fast)</option><option value='6000'>6,000 (smoother)</option></select>")
    body = (f"<h1>Season &amp; playoff outlook</h1>{msg}"
            "<p class='hint'>Runs rest-of-season and playoff bracket simulations with non-season-ending IR stars "
            "auto-activating once playable. Shows All-Play record, schedule luck, remaining matchup win%, playoff "
            "head-to-head odds, top-10 playoff game counts, and championship odds (equal vs. historical streaming).</p>"
            + form("/run", f"<input type='hidden' name='action' value='outlook'><p>{team_sel}{sims_sel}</p>",
                   "Run outlook"))
    return page("Season & playoff outlook", body)


# ----------------------------------------------------------------------------- live page worker
LIVE = {"proc": None, "team": None}


def live_state_path(team):
    return os.path.join(fm.LIVE_DIR, f"state_{team}.json")


def start_live(team):
    """One background worker keeps the Live page's data fresh (see fantasy_model.run_live)."""
    p = LIVE["proc"]
    if p and p.poll() is None and LIVE["team"] == team:
        return
    stop_live()
    os.makedirs(fm.LIVE_DIR, exist_ok=True)
    my = dict(fm.DEFAULT_CONFIG, **read_cfg())["team_id"]
    args = [sys.executable, "-u", MODEL, "live", "--parent", str(os.getpid())]
    if team != my:
        args += ["--team", str(team)]
    if os.environ.get("FM_OFFLINE"):  # for testing
        args += ["--offline", os.environ["FM_OFFLINE"]]
    sp = live_state_path(team)
    try:
        if os.path.isfile(sp) and time.time() - os.path.getmtime(sp) < 1200:
            with open(sp) as fh:
                prev = json.load(fh)
            prev["status"] = "updating"
            prev["message"] = "Refreshing..."
            with open(sp + ".tmp", "w") as fh:
                json.dump(prev, fh)
            os.replace(sp + ".tmp", sp)
        elif os.path.exists(sp):
            os.remove(sp)
    except (OSError, ValueError):
        pass
    log = open(os.path.join(fm.LIVE_DIR, f"live_{team}.log"), "w")
    LIVE["proc"] = subprocess.Popen(args, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, text=True)
    LIVE["team"] = team


def stop_live():
    p = LIVE["proc"]
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
    LIVE["proc"] = None


LIVE_CSS = (".box{background:#eaf7ee;border:1px solid #9fd5ad;border-radius:8px;padding:10px 14px;margin:12px 0}"
            ".box ul{margin:6px 0}.plans{display:flex;gap:24px;flex-wrap:wrap}.plans>div{flex:1;min-width:320px}"
            ".status{font-size:12.5px;color:#555;margin:4px 0 10px}.status b{color:#1d1d1f}"
            ".dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#9aa0a6;margin-right:6px}"
            ".dot.on{background:#1e8e3e;animation:pulse 1.6s infinite}@keyframes pulse{50%{opacity:.35}}"
            "p.note{background:#f5f6f8;border-radius:6px;padding:6px 10px;font-size:13px}")


def live_page(team):
    teams = league_teams()
    my = dict(fm.DEFAULT_CONFIG, **read_cfg())["team_id"]
    opts = "".join(f"<option value='{i}' {'selected' if i == team else ''}>{E(n)}{' (you)' if i == my else ''}</option>"
                   for i, n, _ in teams)
    pick = (f"<form method='get' action='/live' style='display:inline'><select name='team' onchange='this.form.submit()'"
            f" style='padding:3px 6px;border:1px solid #ccc;border-radius:6px'>{opts}</select></form>") if teams else ""
    body = (f"<style>{LIVE_CSS}</style><h1>Live <span id='wk' style='font-weight:normal;color:#555'></span></h1>"
            f"<div class='status'><span id='dot' class='dot'></span><span id='st'>Starting...</span> {pick} "
            + form("/live/replan", f"<input type='hidden' name='team' value='{team}'>", "Re-plan now", "alt")
              .replace("<form", "<form style='display:inline'") + "</div>"
            "<div id='err'></div><div id='notes'></div><div id='top'></div><div id='plan'></div>"
            "<div id='charts'><img id='hist' style='width:750px;max-width:100%'><img id='bars' style='width:750px;max-width:100%'></div>"
            "<div id='days'></div><h3>Your players this week (simulated points)</h3><div id='players'></div>"
            "<h3>Best single moves</h3><div id='moves'></div><h2>Injuries</h2><div id='inj'></div>"
            + fm.TABLE_JS +
            "<script>(function(){var v=-1,team=" + str(team) + ";"
            "function set(id,h){var e=document.getElementById(id);if(e&&h!==undefined&&e.getAttribute('data-h')!==String(h.length)+h.slice(0,200)){"
            "e.innerHTML=h;e.setAttribute('data-h',String(h.length)+h.slice(0,200));}}"
            "function poll(){fetch('/live/state?team='+team,{cache:'no-store'}).then(function(r){return r.json();}).then(function(s){"
            "var st=document.getElementById('st'),dot=document.getElementById('dot');"
            "dot.className='dot'+(s.in_game?' on':'');"
            "if(s.status==='error'){document.getElementById('err').innerHTML='<div class=\"msg\">'+(s.message||'Error')+'</div>';}"
            "else{document.getElementById('err').innerHTML='';}"
            "var t=(s.status==='updating'||s.status==='starting')?'<b>'+(s.message||'Updating...')+'</b> ':'';"
            "if(s.written)t+='Updated '+s.written+(s.in_game?' · games on, updating every couple of minutes':' · next update in about '+Math.round((s.next_in||600)/60)+' min');"
            "if(s.full_at)t+=' · plan from '+s.full_at;st.innerHTML=t||'Starting...';"
            "if(s.week)document.getElementById('wk').textContent='· week '+s.week+' vs '+s.opponent;"
            "if(s.version!==v&&s.top_html){v=s.version;set('notes',s.notes_html);set('top',s.top_html);set('plan',s.plan_html);"
            "set('days',s.days_html);set('players',s.players_html);set('moves',s.moves_html);set('inj',s.injuries_html);"
            "if(s.hist)document.getElementById('hist').src='data:image/png;base64,'+s.hist;"
            "var b=document.getElementById('bars');if(s.bars){b.src='data:image/png;base64,'+s.bars;b.style.display='';}else{b.style.display='none';}"
            "if(window.fmInitTables)window.fmInitTables();}"
            "var nextMs=(s.status==='starting'||s.status==='updating')?1500:5000;"
            "setTimeout(poll,nextMs);}).catch(function(){document.getElementById('st').textContent='Waiting for the app...';setTimeout(poll,3000);});}"
            "poll();})();</script>")
    return page("Live", body)


# ----------------------------------------------------------------------------- jobs
def start_job(title, args):
    jid = secrets.token_hex(4)
    job = {"title": title, "args": args, "lines": [], "start": time.time(), "end": None,
           "code": None, "result": None, "proc": None, "killed": False}
    JOBS[jid] = job

    def run():
        try:
            extra = ["--offline", os.environ["FM_OFFLINE"]] if os.environ.get("FM_OFFLINE") else []  # for testing
            proc = subprocess.Popen([sys.executable, "-u", MODEL] + args + extra, cwd=HERE, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            job["proc"] = proc
            for line in proc.stdout:
                line = line.rstrip()
                job["lines"].append(line)
                m = re.match(r"Report: (.+\.html)$", line)
                if m:
                    job["result"] = m.group(1).strip()
            job["code"] = proc.wait()
        except Exception as e:  # noqa: BLE001
            job["lines"].append(f"Could not start: {e}")
            job["code"] = 1
        job["end"] = time.time()

    threading.Thread(target=run, daemon=True).start()
    return jid


def kill_job(jid):
    """Stop a running job: ask politely, then force it after 3 seconds."""
    job = JOBS.get(jid)
    if not job or job["code"] is not None or not job.get("proc"):
        return False
    job["killed"] = True
    job["lines"].append("Stopped by you.")
    proc = job["proc"]
    proc.terminate()

    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    return True


def kill_button(jid):
    return (f"<form method='post' action='/job/{jid}/kill' style='display:inline'>"
            f"<input type='hidden' name='token' value='{TOKEN}'>"
            f"<button class='kill'>Kill process</button></form>")


def job_view_url(jid):
    job = JOBS[jid]
    res = job["result"]
    if res and os.path.dirname(os.path.abspath(res)) == os.path.abspath(output_dir()):
        return "/view/" + urllib.parse.quote(os.path.basename(res))
    return f"/result/{jid}"


# ----------------------------------------------------------------------------- pages
def home_page(msg=""):
    raw = read_cfg()
    cfg = dict(fm.DEFAULT_CONFIG, **raw)
    has_login = bool(raw.get("espn_s2")) and bool(raw.get("swid"))
    team = raw.get("team_name") or team_name(cfg["team_id"])
    head = (f"<h1>Fantasy Model</h1><p>{E(team)} · league {cfg['league_id']} · season {cfg['season']}</p>"
            if has_login else "<h1>Fantasy Model</h1>")
    if not has_login:
        msg += ("<div class='msg'>No ESPN login saved yet. <a href='/login'>Set it up</a> "
                "(sign in at fantasy.espn.com in Firefox first).</div>")
    running = [(j, v) for j, v in JOBS.items() if v["code"] is None and not v.get("killed")]
    run_html = ("<div class='msg'><b>Running</b>" + "".join(
        f"<div class='running'><a href='/job/{j}'>{E(v['title'])}</a> · {int(time.time() - v['start'])}s {kill_button(j)}</div>"
        for j, v in running) + "</div>") if running else ""

    teams = league_teams()
    team_select = ""
    if teams:
        opts = "".join(f"<option value='{i}' {'selected' if i == cfg['team_id'] else ''}>{E(n)}"
                       f"{' (you)' if i == cfg['team_id'] else ''}{' · ' + rec if rec else ''}</option>"
                       for i, n, rec in teams)
        team_select = ("<label>Team</label><select name='team' style='width:100%;padding:6px 8px;border:1px solid #ccc;"
                       f"border-radius:6px;font-size:13px;background:#fff'>{opts}</select>")
    report = form("/run", "<input type='hidden' name='action' value='report'>" + team_select
                  + field("week", "Week number", "blank = this week", "number")
                  + field("adds", "Planned adds or activations (optional)", "Jaylen Brown@12/14, ...")
                  + field("drops", "Planned drops (optional)", "Coby White@12/14, ...")
                  + field("moves", "Max moves for the plan (optional)", "blank = all you have left", "number")
                  + "<p class='hint'>Win chance, greedy and combination plans, every move ranked, free agents. "
                    "Takes a few minutes.</p>", "Run report")
    pnames = known_player_names()
    plist_html = ("<datalist id='player-list'>" + "".join(f"<option value='{E(n)}'>" for n in pnames) + "</datalist>") if pnames else ""
    player = form("/run", "<input type='hidden' name='action' value='player'>"
                  + "<label>Player name</label><input name='name' type='text' list='player-list' placeholder='e.g. Devin Booker' autocomplete='off'>"
                  + plist_html
                  + "<p class='hint'>Full profile: current, recent, last-season & projected stats, minutes/usage trend charts, "
                    "next 14 days, teammate effects, and complete game log.</p>", "Look up")
    trade = form("/run", "<input type='hidden' name='action' value='trade'>"
                 + field("give", "You give (comma separated)", "RJ Barrett, Jalen Smith")
                 + field("get", "You get (comma separated)", "Donovan Clingan")
                 + "<p class='hint'>Rest-of-season value above replacement.</p>", "Check trade")
    backtest = ("<p class='hint'>Replays past weeks to see which planner's moves really scored more.</p>"
                + form("/run", "<input type='hidden' name='action' value='backtest'>", "My team")
                + form("/run", "<input type='hidden' name='action' value='backtest_all'>", "All 6 teams (takes much longer)", "alt")
                + "<p class='hint' style='margin-top:14px'>How close projections came to real scores, and the best "
                  "recency settings. Fast; also included in every backtest.</p>"
                + form("/run", "<input type='hidden' name='action' value='accuracy'>", "Projection accuracy", "alt"))

    files = []
    od = output_dir()
    if os.path.isdir(od):
        files = sorted((f for f in os.listdir(od) if f.endswith(".html")),
                       key=lambda f: os.path.getmtime(os.path.join(od, f)), reverse=True)[:15]
    recent = ("<ul class='files'>" + "".join(
        f"<li><a href='/view/{urllib.parse.quote(f)}'>{E(f[:-5])}</a></li>" for f in files) + "</ul>") if files \
        else "<p class='hint'>Nothing yet.</p>"

    live_link = ("<div class='msg ok' style='font-size:14px'><b><a href='/live'>Open Live</a></b>: win chance, "
                 "today's moves and games in progress, updating by itself (every couple of minutes during games). "
                 "Injury return dates and roster moves are picked up automatically.</div>") if has_login else ""
    body = (head + msg + run_html + live_link + "<div class='grid'>"
            f"<div class='card'><h2>Weekly report</h2>{report}</div>"
            f"<div class='card'><h2>Player lookup</h2>{player}<h2 style='margin-top:18px'>Trade check</h2>{trade}"
            "<h2 style='margin-top:18px'>Trade finder</h2><p class='hint'>Pick players on any team and see fair offers "
            "from every other team.</p><a href='/tradefinder'><button type='button'>Open trade finder</button></a></div>"
            f"<div class='card'><h2>Backtest</h2>{backtest}"
            "<h2 style='margin-top:18px'>Season &amp; playoff outlook</h2><p class='hint'>All-Play luck, remaining "
            "matchup odds, playoff H2H matrix, and championship simulations.</p>"
            "<a href='/outlook'><button type='button'>Open outlook</button></a>"
            f"<h2 style='margin-top:18px'>Recent results</h2>{recent}</div>"
            "</div><p style='margin-top:28px'>" + form("/quit", "", "Quit app", "alt")
            + " <span class='hint'>The app also quits by itself a few seconds after you close its last tab.</span></p>")
    return page("Fantasy Model", body, nav=False)


def job_page(jid):
    job = JOBS[jid]
    body = (f"<h1>{E(job['title'])}</h1><p id='st'>Working… <span id='t'>0</span>s"
            f"<span id='kb'>{kill_button(jid) if job['code'] is None else ''}</span></p>"
            f"<pre class='log' id='log'></pre>"
            "<script>"
            f"function tick(){{fetch('/job/{jid}.json').then(r=>r.json()).then(j=>{{"
            "document.getElementById('log').textContent=j.lines.join('\\n');"
            "document.getElementById('t').textContent=j.elapsed;"
            "if(j.done){if(j.ok&&j.url){location.replace(j.url);}else{"
            "document.getElementById('st').innerHTML=j.killed?'<b>Stopped.</b> <a href=\\'/\\'>Back to home</a>':"
            "(j.ok?'Done.':'<b>Something went wrong.</b> The message is below.');}}"
            "else setTimeout(tick,1000);}).catch(()=>setTimeout(tick,2000));}tick();"
            "</script>")
    return page(job["title"], body)


def login_page(msg="", teams=None):
    cfg = dict(fm.DEFAULT_CONFIG, **read_cfg())
    status = ("<div class='msg ok'>A login is saved.</div>" if cfg.get("espn_s2") and cfg.get("swid")
              else "<div class='msg'>No login saved yet.</div>")
    league = (field("league_id", "League ID", value=cfg["league_id"], kind="number")
              + field("season", "Season", value=cfg["season"], kind="number"))
    if teams:
        opts = "".join(
            f"<label><input type='radio' name='team' value='{t['id']}' {'checked' if str(t['id']) == str(cfg.get('team_id')) else ''}> "
            f"{E(t['name'])} ({t['rec']})</label>" for t in teams)
        body = ("<h1>ESPN login</h1><div class='msg ok'>ESPN accepted the login. Which team is yours?</div>"
                + form("/login/save", opts, "Save"))
        return page("ESPN login", body)
    body = ("<h1>ESPN login</h1>" + msg + status
            + "<p>If ESPN starts refusing, sign out of fantasy.espn.com and back in, then use the button below.</p>"
            "<div class='grid'><div class='card'><h2>Use your Firefox login</h2>"
            + form("/login", "<input type='hidden' name='mode' value='firefox'>" + league
                   + "<p class='hint'>Reads the espn_s2 and SWID cookies Firefox saved when you signed in.</p>",
                   "Use Firefox login")
            + "</div><div class='card'><h2>Or paste the two cookies</h2>"
            + form("/login", "<input type='hidden' name='mode' value='manual'>"
                   + field("espn_s2", "espn_s2") + field("swid", "SWID") + league,
                   "Test and continue", "alt")
            + "</div></div>")
    return page("ESPN login", body)


def settings_page(msg=""):
    cfg = read_cfg()
    shown = {k: v for k, v in cfg.items() if k not in ("espn_s2", "swid")}
    help_ = ("<p class='hint'><b>keep</b>: players the planner never drops. <b>overrides</b>: injury notes, e.g. "
             "<code>\"Jaylen Brown\": {\"back\": \"12/14\", \"p\": 0.85, \"until\": \"12/31\"}</code>. "
             "back = won't play before this date, p = chance he plays each game, mult = scale his projection, "
             "until = when the note stops applying. Your ESPN login is kept but not shown here.</p>")
    body = ("<h1>Injury notes &amp; settings</h1>" + msg + help_
            + form("/settings", f"<textarea name='json' rows='26'>{E(json.dumps(shown, indent=2, ensure_ascii=False))}</textarea>",
                   "Save"))
    return page("Settings", body)


# ----------------------------------------------------------------------------- login helpers
def test_login(s2, swid, lid, season):
    import requests
    swid = "{" + swid.strip().strip('"').strip("{}") + "}"
    url = f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{season}/segments/0/leagues/{lid}"
    r = requests.get(url, params={"view": "mTeam"}, cookies={"espn_s2": s2, "SWID": swid}, timeout=30)
    if r.status_code != 200:
        return None, swid, f"ESPN said {r.status_code}. Check that you're signed in and the league ID is right."
    teams = []
    for t in r.json().get("teams", []):
        rec = t.get("record", {}).get("overall", {})
        teams.append({"id": t["id"], "name": t.get("name", "?"), "rec": f"{rec.get('wins', 0)}-{rec.get('losses', 0)}"})
    return teams, swid, ""


# ----------------------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _host_ok(self):
        host = (self.headers.get("Host") or "").lower()
        return host in (f"127.0.0.1:{STATE['port']}", f"localhost:{STATE['port']}")

    def send(self, body, code=200, ctype="text/html; charset=utf-8"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def redirect(self, url):
        self.send_response(303)
        self.send_header("Location", url)
        self.end_headers()

    def serve_report(self, path):
        with open(path, encoding="utf-8") as f:
            doc = f.read()
        bar = ""
        if os.path.basename(path).startswith("player_") or "fm-player-roster" in doc or "data-player=" in doc:
            bar = player_switcher_bar(doc)
        doc = doc.replace("<body>", f"<body>{HEARTBEAT}<style>{NAV_CSS}</style>{NAV}{bar}", 1)
        self.send(doc)

    # ---- GET
    def _tab_event(self, alive):
        """A page's heartbeat (alive) or its closing beacon. Returns True if accepted."""
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        tab, tok = (q.get("tab") or [""])[0], (q.get("t") or [""])[0]
        if not self._host_ok() or tok != TOKEN or not re.fullmatch(r"\w{1,20}", tab):
            return False
        now = time.monotonic()
        if alive:
            TABS[tab] = now
            TAB_STATE["ever"] = True
        else:
            TABS.pop(tab, None)
        TAB_STATE["last_event"] = now
        return True

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/hb":  # heartbeats don't count as use for the 4-hour idle limit
            ok = self._tab_event(True)
            return self.send("ok" if ok else "Forbidden", 200 if ok else 403, "text/plain")
        STATE["last_seen"] = time.time()
        if not self._host_ok():
            return self.send("Forbidden", 403, "text/plain")
        if path == "/":
            return self.send(home_page())
        if path == "/ping":
            return self.send("fantasy-model", ctype="text/plain")
        if path == "/settings":
            return self.send(settings_page())
        if path == "/login":
            return self.send(login_page())
        if path == "/tradefinder":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            my = dict(fm.DEFAULT_CONFIG, **read_cfg())["team_id"]
            try:
                team = int((q.get("team") or [my])[0])
            except ValueError:
                team = my
            return self.send(tradefinder_page(team))
        if path == "/outlook":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            my = dict(fm.DEFAULT_CONFIG, **read_cfg())["team_id"]
            try:
                team = int((q.get("team") or [my])[0])
            except ValueError:
                team = my
            return self.send(outlook_page(team))
        if path in ("/live", "/live/state"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            my = dict(fm.DEFAULT_CONFIG, **read_cfg())["team_id"]
            try:
                team = int((q.get("team") or [my])[0])
            except ValueError:
                team = my
            if path == "/live":
                start_live(team)
                return self.send(live_page(team))
            if LIVE["team"] != team or not LIVE["proc"] or LIVE["proc"].poll() is not None:
                start_live(team)  # e.g. the worker stopped: start it again
            try:
                with open(live_state_path(team)) as f:
                    body = f.read()
            except OSError:
                body = json.dumps({"status": "starting", "message": "Loading your league (about a minute)..."})
            return self.send(body, ctype="application/json")
        m = re.match(r"^/job/(\w+)(\.json)?$", path)
        if m and m.group(1) in JOBS:
            jid, job = m.group(1), JOBS[m.group(1)]
            if m.group(2):
                done = job["code"] is not None
                return self.send(json.dumps({
                    "lines": job["lines"][-60:], "done": done, "ok": done and job["code"] == 0 and not job["killed"],
                    "killed": job["killed"],
                    "elapsed": int((job["end"] or time.time()) - job["start"]),
                    "url": job_view_url(jid) if done and job["result"] else None}), ctype="application/json")
            return self.send(job_page(jid))
        m = re.match(r"^/view/([\w.\-]+\.html)$", urllib.parse.unquote(path))
        if m:
            f = os.path.join(output_dir(), m.group(1))
            if os.path.isfile(f):
                return self.serve_report(f)
        m = re.match(r"^/result/(\w+)$", path)
        if m and m.group(1) in JOBS and JOBS[m.group(1)]["result"]:
            f = JOBS[m.group(1)]["result"]
            if os.path.abspath(f).startswith(TMP) and os.path.isfile(f):
                return self.serve_report(f)
        self.send(page("Not found", "<h1>Not found</h1>"), 404)

    # ---- POST
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if urllib.parse.urlparse(self.path).path == "/bye":
            if n:
                self.rfile.read(n)
            ok = self._tab_event(False)
            return self.send("ok" if ok else "Forbidden", 200 if ok else 403, "text/plain")
        STATE["last_seen"] = time.time()
        data = urllib.parse.parse_qs(self.rfile.read(n).decode("utf-8"), keep_blank_values=True)
        g = lambda k: (data.get(k) or [""])[0].strip()
        if not self._host_ok() or g("token") != TOKEN:
            return self.send("Forbidden: reload the Fantasy Model page and try again.", 403, "text/plain")
        path = urllib.parse.urlparse(self.path).path

        if path == "/run":
            self.form_data = data
            return self.run_action(g)
        m = re.match(r"^/job/(\w+)/kill$", path)
        if m:
            kill_job(m.group(1))
            return self.redirect(f"/job/{m.group(1)}" if "job" in (self.headers.get("Referer") or "") else "/")
        if path == "/settings":
            try:
                new = json.loads(data.get("json", ["{}"])[0])
                if not isinstance(new, dict):
                    raise ValueError("the settings must be one { ... } block")
            except ValueError as e:
                return self.send(settings_page(f"<div class='msg'>Not saved: {E(str(e))}. Check for a missing comma "
                                               f"or quote.</div>"))
            cur = read_cfg()
            new = {k: v for k, v in new.items() if k not in ("espn_s2", "swid")}
            for k in ("espn_s2", "swid"):
                if k in cur:
                    new[k] = cur[k]
            with open(CFG_PATH, "w") as f:
                json.dump(new, f, indent=2, ensure_ascii=False)
            return self.send(settings_page("<div class='msg ok'>Saved. The next run uses these settings.</div>"))
        if path == "/login":
            lid, season = g("league_id") or fm.DEFAULT_CONFIG["league_id"], g("season") or fm.DEFAULT_CONFIG["season"]
            if g("mode") == "firefox":
                found = fm.find_browser_cookies()
                if not found:
                    return self.send(login_page("<div class='msg'>No ESPN login found in Firefox. Sign in at "
                                                "fantasy.espn.com in Firefox, or paste the cookies instead.</div>"))
                s2, swid = found["espn_s2"], found["swid"]
            else:
                s2, swid = g("espn_s2").strip('"'), g("swid")
                if not s2 or not swid:
                    return self.send(login_page("<div class='msg'>Paste both cookies.</div>"))
            try:
                teams, swid, err = test_login(s2, swid, lid, season)
            except Exception as e:  # noqa: BLE001
                teams, err = None, f"Couldn't reach ESPN ({e})."
            if not teams:
                return self.send(login_page(f"<div class='msg'>{E(err)}</div>"))
            PENDING_LOGIN.clear()
            PENDING_LOGIN.update({"espn_s2": s2, "swid": swid, "league_id": int(lid), "season": int(season),
                                  "teams": teams})
            return self.send(login_page(teams=teams))
        if path == "/login/save":
            if not PENDING_LOGIN or not g("team"):
                return self.redirect("/login")
            raw = read_cfg()
            if not raw and os.path.exists(os.path.join(HERE, "config.example.json")):
                with open(os.path.join(HERE, "config.example.json")) as f:
                    raw = json.load(f)
            tid = int(g("team"))
            raw.update({k: PENDING_LOGIN[k] for k in ("espn_s2", "swid", "league_id", "season")})
            raw["team_id"] = tid
            raw["team_name"] = next((t["name"] for t in PENDING_LOGIN["teams"] if t["id"] == tid), "")
            with open(CFG_PATH, "w") as f:
                json.dump(raw, f, indent=2, ensure_ascii=False)
            PENDING_LOGIN.clear()
            return self.send(home_page("<div class='msg ok'>Login saved.</div>"))
        if path == "/live/replan":
            team = int(g("team")) if g("team").isdigit() else dict(fm.DEFAULT_CONFIG, **read_cfg())["team_id"]
            os.makedirs(fm.LIVE_DIR, exist_ok=True)
            open(os.path.join(fm.LIVE_DIR, f"replan_{team}"), "w").close()
            return self.redirect(f"/live?team={team}")
        if path == "/quit":
            self.send(page("Closed", "<h1>Fantasy Model closed</h1><p>You can close this tab. "
                                     "Double-click Fantasy Model to start it again.</p>", nav=False, heartbeat=False))
            threading.Thread(target=STATE["server"].shutdown, daemon=True).start()
            return
        self.send(page("Not found", "<h1>Not found</h1>"), 404)

    def run_action(self, g):
        act = g("action")
        mine = int(read_cfg().get("team_id", fm.DEFAULT_CONFIG["team_id"]))
        if act == "report":
            args = ["report"]
            if g("week"):
                args += ["--week", str(int(g("week")))]
            if g("moves"):
                args += ["--moves", str(int(g("moves")))]
            for flag, key in (("--activate", "adds"), ("--drop", "drops")):
                for item in split_list(g(key)):
                    if not re.match(r"^.+@\s*\d{1,2}/\d{1,2}$", item):
                        return self.send(home_page(f"<div class='msg'>“{E(item)}” needs a date, like "
                                                   f"Jaylen Brown@12/14.</div>"))
                    name, day = item.rsplit("@", 1)
                    args += [flag, f"{name.strip()}@{day.strip()}"]
            mine = int(read_cfg().get("team_id", fm.DEFAULT_CONFIG["team_id"]))
            title = f"Week {g('week')} report" if g("week") else "This week's report"
            if g("team") and g("team").isdigit() and int(g("team")) != mine:
                args += ["--team", g("team")]
                title += f" for {team_name(int(g('team')))}"
        elif act == "player":
            if not g("name"):
                return self.redirect("/")
            args = ["player", g("name"), "--html", os.path.join(TMP, f"player_{secrets.token_hex(3)}.html")]
            title = f"Player: {g('name')}"
        elif act == "trade":
            give, get = split_list(g("give")), split_list(g("get"))
            if not give or not get:
                return self.send(home_page("<div class='msg'>Enter at least one player on each side.</div>"))
            args = ["trade", "--give", *give, "--get", *get, "--html", os.path.join(TMP, f"trade_{secrets.token_hex(3)}.html")]
            title = f"Trade: {', '.join(give)} for {', '.join(get)}"
        elif act == "tradefinder":
            give = [x.strip() for x in (getattr(self, "form_data", {}) or {}).get("give", []) if x.strip()]
            team = int(g("team")) if g("team").isdigit() else mine
            if not give:
                return self.send(tradefinder_page(team, "<div class='msg'>Tick at least one player.</div>"))
            args = ["tradefinder", "--give", *give, "--playoff-weight", g("pw") or "1.5"]
            sz = g("size")
            if sz.startswith("exact:") and sz[6:].isdigit():
                k_back = max(1, min(5, int(sz[6:])))
                args += ["--min-get", str(k_back), "--max-get", str(k_back)]
            elif sz == "2":
                args += ["--max-get", str(len(give) + 2)]
            if g("ex_ratio"):
                args += ["--min-excess-ratio", g("ex_ratio")]
            if g("opp_stream") and g("opp_stream").isdigit():
                args += ["--opp-min-stream", g("opp_stream")]
            if team != mine:
                args += ["--team", str(team)]
            back_lbl = f" → {sz[6:]} back" if (sz.startswith("exact:") and sz[6:].isdigit()) else ""
            title = f"Trade finder: {', '.join(give)}{back_lbl}" + (f" ({team_name(team)})" if team != mine else "")
        elif act == "outlook":
            team = int(g("team")) if g("team").isdigit() else mine
            sims = int(g("sims")) if g("sims").isdigit() else 3000
            args = ["outlook", "--sims", str(sims)]
            if team != mine:
                args += ["--team", str(team)]
            title = f"Season & playoff outlook ({team_name(team)})"
        elif act == "accuracy":
            args, title = ["accuracy"], "Projection accuracy"
        elif act in ("backtest", "backtest_all"):
            args = ["backtest"] + (["--all-teams"] if act == "backtest_all" else [])
            title = "Backtest" + (" (all teams)" if act == "backtest_all" else "")
        else:
            return self.redirect("/")
        self.redirect(f"/job/{start_job(title, args)}")


def running_instance():
    """Return the port of an app that's already running, or None."""
    try:
        with open(PORT_FILE) as f:
            port = int(f.read().strip())
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/ping", timeout=1.5) as r:
            if r.read().decode() == "fantasy-model":
                return port
    except Exception:  # noqa: BLE001
        pass
    return None


def free_port(start):
    for port in range(start, start + 20):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("No free port found.")


def idle_watch():
    while True:
        time.sleep(60)
        busy = any(j["code"] is None for j in JOBS.values())
        if not busy and time.time() - STATE["last_seen"] > IDLE_HOURS * 3600:
            STATE["server"].shutdown()
            return


def tab_watch():
    """Quit once every app tab has closed: no open tab for a few seconds (moving between pages reopens one
    right away), or no heartbeat for a while (browser closed). Waits for running jobs to finish first.
    Uses time.monotonic(), which stops while the Mac sleeps, so a sleeping laptop doesn't close the app."""
    while True:
        time.sleep(2)
        if not TAB_STATE["ever"]:
            continue  # no page has loaded yet
        now = time.monotonic()
        for t, ts in list(TABS.items()):
            if now - ts > TAB_TIMEOUT:
                TABS.pop(t, None)
        busy = any(j["code"] is None for j in JOBS.values())
        if not TABS and not busy and now - TAB_STATE["last_event"] >= TAB_GRACE:
            print(f"{dt.datetime.now():%Y-%m-%d %H:%M} All tabs closed; quitting.", flush=True)
            STATE["server"].shutdown()
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true", help="open the app in your browser")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    port = running_instance()
    if port:
        if args.open:
            webbrowser.open(f"http://127.0.0.1:{port}/")
        print(f"Already running at http://127.0.0.1:{port}/")
        return
    port = free_port(args.port)
    STATE["port"] = port
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    STATE["server"] = server
    with open(PORT_FILE, "w") as f:
        f.write(str(port))
    threading.Thread(target=idle_watch, daemon=True).start()
    threading.Thread(target=tab_watch, daemon=True).start()
    url = f"http://127.0.0.1:{port}/" + ("" if read_cfg().get("espn_s2") else "login")
    print(f"{dt.datetime.now():%Y-%m-%d %H:%M} Fantasy Model running at {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        stop_live()
        try:
            os.remove(PORT_FILE)
        except OSError:
            pass


if __name__ == "__main__":
    main()
