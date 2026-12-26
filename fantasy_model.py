#!/usr/bin/env python3
"""
ESPN fantasy basketball (points league) model.

What it does
  - Projects every rostered player and top free agent (recency-weighted average,
    game-to-game standard deviation, chance of playing each day, teammate effects).
  - Simulates your weekly matchup thousands of times with daily lineup limits.
  - Ranks add/drop moves (including "drop after his last game" swaps) by win probability.
  - Builds a multi-move streaming plan for the week.
  - Values trades on rest-of-season points above replacement.
  - Saves everything (every simulation, every ranked move, every player) to CSV/Excel
    plus an HTML report with charts.

Usage examples
  python fantasy_model.py report                 # full report for this week and next week
  python fantasy_model.py matchup --week 9
  python fantasy_model.py streamers --week 9
  python fantasy_model.py plan --week 9 --moves 4
  python fantasy_model.py need --day 12/10
  python fantasy_model.py player "Pascal Siakam"
  python fantasy_model.py trade --give "Pascal Siakam" --get "Jaylen Brown"

Settings live in config.json next to this file (see config.example.json).
"""
import argparse
import base64
import copy
import glob
import io
import json
import os
import shutil
import sqlite3
import sys
import re
import tempfile
import time
import webbrowser
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ET = ZoneInfo("America/New_York")

DEFAULT_CONFIG = {
    "league_id": 1033617161,
    "season": 2027,
    "team_id": 6,
    "espn_s2": "",
    "swid": "",
    "replacement_level": "auto",
    "lineup_slots": 10,
    "simulations": 10000,
    "streamer_simulations": 4000,
    "recency_half_life_games": 8,
    "prior_weight_games": 8,
    "free_agent_pool": 120,
    "keep": [],
    "overrides": {},
    "output_dir": "output",
    "model_opp_streaming": True,   # add the opponent's expected future pickups to their total
    "opp_points_per_move": 15.0,   # used until a backtest has measured each team's real streaming
    "opp_stream_default": 60.0,    # points per week from pickups, for a team with no history
    "waiver_days": 2,              # dropped players can't be added for this many days (backtest)
    "active_roster_size": 13,      # roster spots not counting IR; a player coming off IR needs one of them
    "weekly_move_limit": "auto",   # "auto" reads ESPN's acquisitionSettings (handles short/holiday weeks),
                                   # or set an integer, None (no limit), or "game_days"
    "max_planned_moves": 10,       # most moves a plan may suggest in one week
    "decided_high": 0.95,          # at or above this win chance (or at or below decided_low) the week is decided:
    "decided_low": 0.05,           # the plan switches to setting up next week now
    "live_simulations": 4000,      # Live page: simulations per quick update
    "live_game_minutes": 2,        # Live page: update this often while games are on
    "live_idle_minutes": 10,       # ... and this often otherwise
    "live_full_minutes": 30,       # full re-plan at least this often (sooner when something changes)
    "opponent_adjustment": "auto", # scale projections by the opponent: "auto" (only if it tested better), "on", "off"
    "projection_method": "auto",   # "points", "minutes" (minutes x points per minute), or "auto" (whichever tested better)
    "back_to_back_adjustment": "auto",  # scale scoring on the 2nd night of back-to-backs: "auto", "on", "off"
    "availability_calibration": "auto", # recalibrate chance of playing from how often players really played
    "small_sample_shrink": "auto", # pull projections of players with no usable last season toward replacement level
    "gain_calibration": "auto",    # scale planners' expected gains by what they really delivered in backtests
    "shooting_regression": 0.75,   # share of shooting luck taken out of past games (0 = off, 1 = all of it): each game
                                   # is rescored as if he shot his true percentages (this season + last, pulled to league average)
    "age_adjustment": True,        # scale last season's average by the usual change for his age
    "return_ramp": [0.90, 0.95],   # scoring in his 1st and 2nd games back after missing 4+ straight games
}
STREAM_CACHE = os.path.join(HERE, ".team_streaming.json")


# ----------------------------------------------------------------------------- helpers
def load_config(path):
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        with open(path) as f:
            cfg.update(json.load(f))
    cfg["espn_s2"] = os.environ.get("ESPN_S2", cfg["espn_s2"])
    cfg["swid"] = os.environ.get("ESPN_SWID", cfg["swid"])
    return cfg


SIM_AVAIL_PHI = 0.75   # latent AR(1) health persistence across game days (matches empirical lag-1 r ≈ 0.44)
SIM_RHO_TEAM = 0.050   # empirical same-team same-game residual correlation (2024-27 NBA logs)
SIM_RHO_GAME = 0.015   # empirical opposing-team same-game residual correlation (2024-27 NBA logs)


def _norm_ppf(p):
    """Inverse standard normal CDF for scalar probability p in (0, 1)."""
    from scipy.special import ndtri
    return float(ndtri(np.clip(p, 1e-6, 1.0 - 1e-6)))


def poisson_binomial_topk(ps, ms, slots):
    """Expected points and games from players sorted by mean, where only the first
    `slots` available players start."""
    dist = np.array([1.0])
    exp_pts, exp_g, contrib = 0.0, 0.0, []
    for p, m in zip(ps, ms):
        p_start = p * dist[: min(slots, len(dist))].sum()
        exp_pts += p_start * m
        exp_g += p_start
        contrib.append(p_start * m)
        nd = np.zeros(len(dist) + 1)
        nd[:-1] += dist * (1 - p)
        nd[1:] += dist * p
        dist = nd
    return exp_pts, exp_g, contrib


# ----------------------------------------------------------------------------- data access
class ESPN:
    def __init__(self, cfg, offline=None, save_dir=None):
        self.cfg, self.offline, self.save_dir = cfg, offline, save_dir
        self.base = (f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/"
                     f"{cfg['season']}/segments/0/leagues/{cfg['league_id']}")
        self.sched_url = (f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/"
                          f"{cfg['season']}?view=proTeamSchedules_wl")
        if not offline:
            import requests
            self.sess = requests.Session()
            if cfg["espn_s2"] and cfg["swid"]:
                self.sess.cookies.set("espn_s2", cfg["espn_s2"])
                self.sess.cookies.set("SWID", cfg["swid"])

    def get(self, name, url, params=None, filt=None):
        if self.offline:
            with open(os.path.join(self.offline, name + ".json")) as f:
                return json.load(f)
        headers = {"X-Fantasy-Filter": json.dumps(filt)} if filt else {}
        import requests
        for attempt in range(2):
            try:
                r = self.sess.get(url, params=params, headers=headers, timeout=30)
                break
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                if attempt == 1:
                    raise
                time.sleep(0.5)
        if r.status_code in (401, 403):
            sys.exit("ESPN refused the request: your login has probably expired. "
                     "Open Fantasy Model and click 'ESPN login' (or run: python fantasy_model.py setup).")
        r.raise_for_status()
        data = r.json()
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
            with open(os.path.join(self.save_dir, name + ".json"), "w") as f:
                json.dump(data, f)
        return data


def ensure_solver():
    """The integer-program planner needs scipy. Install it into this environment the first time."""
    try:
        import scipy.optimize  # noqa: F401
        return True
    except ImportError:
        import subprocess
        print("Installing the optimization solver (one time, about 30 seconds)...", flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scipy"], capture_output=True, text=True)
        if r.returncode != 0:
            print("Could not install scipy, so the integer-program planner is skipped. "
                  "Run install.command again to retry.", flush=True)
            return False
        import importlib
        importlib.invalidate_caches()
        return True


# ----------------------------------------------------------------------------- injury news (for the backtest)
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "eleven": 11, "twelve": 12, "a": 1, "an": 1, "several": 3, "a few": 2, "a couple": 2}
_N = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several|a few|a couple|an|a)"
# Injury news is judged by its headline (e.g. "Grizzlies' Cameron Boozer: Out at least four weeks").
# Game recaps ("Strong outing in win") are ignored, so stats can't be mistaken for injuries.
_H_SEASON = re.compile(
    r"season-ending|out for (?:the )?(?:remainder of (?:the )?)?season|"
    r"miss(?:ing)? (?:the )?(?:rest|remainder) of (?:the )?season|"
    r"shut down for (?:the )?season|\btorn (?:acl|achilles)\b")
_H_LONG = re.compile(
    r"season-ending|out for (?:the )?(?:remainder of (?:the )?)?season|"
    r"miss(?:ing)? (?:the )?(?:rest|remainder) of (?:the )?season|"
    r"shut down for (?:the )?season|out indefinitely|no timetable|\bsurgery\b|\btorn\b|\bfractur")
_H_NOT_BACK = re.compile(r"\b(won't|will not|not|unlikely to|doubtful to|no timetable)\b")
_H_LONG_PAST = re.compile(r"\b(?:return(?:ing|ed)? from|play(?:ing|ed)? through|recover(?:ing|ed)? from|"
                          r"offseason|last season|previous|prior)\b[^.;]{0,35}$")


def _is_long_injury(head, story):
    """True when news describes an active season-ending, indefinite, surgical, torn, or fractured absence
    (ignoring retrospective mentions like 'returning from a fractured thumb' or 'offseason surgery')."""
    if _H_LONG.search(head):
        return True
    if not _H_OUT.search(head):
        return False
    snip = story[:300]
    for m in _H_LONG.finditer(snip):
        prefix = snip[max(0, m.start() - 45):m.start()]
        if not _H_LONG_PAST.search(prefix):
            return True
    return False
_H_BACK = re.compile(r"\b(cleared|will play|available|returns?|returning|back in (the )?lineup|set to return|"
                     r"will suit up|good to go|activated|in lineup|will start|starting|plays through|active)\b")
_H_OUT = re.compile(r"\b(out|ruled out|won't play|will not play|sidelined|miss|misses|missing|inactive|sits|"
                    r"sitting|not playing|week-to-week|doubtful|shut down|remains out|still out)\b")
_H_DTD = re.compile(r"\b(questionable|probable|game-time|day-to-day|uncertain|iffy|limited|managing)\b")
_DUR = re.compile(
    r"(?:re-?evaluated in|reevaluated in|at least|for|about|roughly|approximately|around|another|next|"
    r"minimum of|up to|in|miss|misses|missing|sidelined|out)\s+"
    r"(?:(?:the\s+next|at\s+least|minimum\s+of|about|roughly|approximately|around|up\s+to|another)\s+)*"
    + _N + r"(?:\s*(?:-|to|-to-)\s*" + _N + r")?[\s-]*(week|month|game|day)s?\b")
_INJ_SENT = re.compile(r"\b(miss|misses|missing|sidelined|out|re-?evaluat|reevaluat|recover|timeline|absence|"
                       r"expected to return|surgery|sprain|strain|injur)\w*")
_STAT_SENT = re.compile(r"\b(last|past|previous|straight|consecutive|averag|in each of|scor|points|rebounds|assists)\w*")
_AT_LEAST = re.compile(r"\b(at least|minimum of|no less than)\b")

# Injury-type post-reevaluation & timeline buffers: passing a re-evaluation checkup clears a player to start
# ramping up (conditioning / 5-on-5), not to play that night—soft-tissue & structural injuries take longer.
# Each entry: (regex, label, reeval_extra_days, reeval_p, reeval_k_post, at_least_extra_days, timeline_p, timeline_k_post)
_INJ_TYPE_RULES = [
    (re.compile(r"\b(acl|achilles|meniscus|mcl|lcl|pcl|knee|fractur\w*|stress|foot|plantar|surgery|back|lumbar|spine|disc|pelvis)\b"),
     None, 10, 0.30, 4.5, 5, 0.55, 3.0),
    (re.compile(r"\b(hamstring|calf|groin|adductor|quad(?:riceps)?|oblique|abdominal|hip)\b"),
     None, 7, 0.35, 4.0, 4, 0.55, 3.0),
    (re.compile(r"\b(ankle|shoulder|wrist|hand|thumb|finger|elbow|rib|toe|heel|shin|concussion)\b"),
     None, 5, 0.45, 3.0, 3, 0.65, 2.5),
]
_INJ_TYPE_DEFAULT = ("injury", 5, 0.45, 3.0, 2, 0.65, 2.5)


def _classify_injury(text):
    """Identify the injury category and its realistic post-reeval/timeline ramp parameters from news text."""
    low = (text or "").lower()
    for pat, lbl, r_days, r_p, r_k, al_days, t_p, t_k in _INJ_TYPE_RULES:
        m = pat.search(low)
        if m:
            return (lbl or m.group(1)), r_days, r_p, r_k, al_days, t_p, t_k
    return _INJ_TYPE_DEFAULT


def _num(x):
    return float(x) if x.isdigit() else float(_NUM.get(x, 1))


def news_items(data):
    """ESPN player news -> [(published datetime in ET, headline status text, story text)], newest first."""
    feed = data.get("feed") or data.get("articles") or data.get("news") or []
    out = []
    for x in feed:
        ts = x.get("published") or x.get("lastModified") or x.get("date")
        if not ts:
            continue
        try:
            when = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(ET)
        except ValueError:
            continue
        head = re.sub(r"<[^>]+>", " ", str(x.get("headline") or "")).lower()
        head = head.split(":", 1)[1] if ":" in head else head  # "Team's Player: Status" -> "status"
        story = re.sub(r"<[^>]+>", " ", " ".join(str(x.get(k) or "") for k in ("description", "story"))).lower()
        out.append((when, head.strip(), story))
    return sorted(out, key=lambda t: t[0], reverse=True)


def _parse_duration(head, story):
    """Parse a stated absence or re-evaluation timeline ('re-evaluated in approximately three weeks',
    'at least four weeks') and add an injury-type-aware post-reeval/ramp buffer.
    Returns dict {base_days, extra_days, total_days, is_reeval, is_at_least, inj_type, p, k_post} or None."""
    inj_ctx = head + " " + story[:450]
    inj_type, r_days, r_p, r_k, al_days, t_p, t_k = _classify_injury(inj_ctx)
    texts = [head] + [s_ for s_ in re.split(r"(?<=[.!?])\s+", story) if _INJ_SENT.search(s_) and not _STAT_SENT.search(s_)]
    for t in texts:
        base_days = None
        is_reeval = bool(re.search(r"\bre-?evaluat|\breevaluat", t))
        is_at_least = bool(_AT_LEAST.search(t))
        m = _DUR.search(t)
        if m:
            lo = _num(m.group(1))
            hi = _num(m.group(2)) if m.group(2) else lo
            base_days = {"week": 7.0, "month": 30.0, "day": 1.0, "game": 2.1}[m.group(3)] * (lo + hi) / 2.0
        elif re.search(r"\b(at least|about|roughly|approximately|around)\s+a\s+month\b", t):
            base_days = 30.0
        if base_days is not None:
            if is_reeval:
                extra = r_days
                p_ret, k_post = r_p, r_k
            elif is_at_least:
                extra = al_days
                p_ret, k_post = t_p, t_k
            else:
                extra = 0
                p_ret, k_post = t_p, t_k
            return {
                "base_days": base_days, "extra_days": extra, "total_days": base_days + extra,
                "is_reeval": is_reeval, "is_at_least": is_at_least, "inj_type": inj_type,
                "p": p_ret, "k_post": k_post,
            }
    return None


def _duration_info(head, story):
    """Backward-compatible wrapper returning (total timedelta, is_reeval) or (None, False)."""
    pd_ = _parse_duration(head, story)
    if not pd_:
        return None, False
    return dt.timedelta(days=pd_["total_days"]), pd_["is_reeval"]


def _duration(head, story):
    """Timedelta from a stated time out, or None."""
    return _duration_info(head, story)[0]


def injury_from_news(items, cutoff, lookback_days=35):
    """What a fantasy manager could have known at `cutoff` from injury news alone.
    Returns {"status", "back", "reeval_date", "when", "reeval", "inj_type", "extra_days", "p", "k_post"} or None."""
    recent = [x for x in items if x[0] <= cutoff and (cutoff - x[0]).days <= lookback_days]
    pending_out = None
    for when, head, story in recent:  # newest first
        if _is_long_injury(head, story):
            return {"status": "OUT", "back": (when + dt.timedelta(weeks=10)).date(), "when": when, "reeval": False}
        if _H_BACK.search(head) and not _H_NOT_BACK.search(head) and not _H_OUT.search(head):
            return pending_out or {"status": "ACTIVE", "back": None, "when": when, "reeval": False}
        if _H_OUT.search(head) or (_H_BACK.search(head) and _H_NOT_BACK.search(head)):
            pd_ = _parse_duration(head, story)
            if pd_ is not None:
                return {
                    "status": "OUT", "back": (when + dt.timedelta(days=pd_["total_days"])).date(),
                    "reeval_date": (when + dt.timedelta(days=pd_["base_days"])).date() if pd_["is_reeval"] else None,
                    "when": when, "reeval": pd_["is_reeval"], "is_at_least": pd_["is_at_least"],
                    "inj_type": pd_["inj_type"], "extra_days": pd_["extra_days"],
                    "p": pd_["p"], "k_post": pd_["k_post"],
                }
            # a single-game "out" note during a longer absence: keep looking for the timeline
            pending_out = pending_out or {"status": "OUT", "back": None, "when": when, "reeval": False}
            continue
        if _H_DTD.search(head):
            return pending_out or {"status": "DAY_TO_DAY", "back": None, "when": when, "reeval": False}
        if _INJ_SENT.search(head) and not _STAT_SENT.search(head):
            # injury news without "out" in the headline ("will be re-evaluated in 7-10 days after an MRI")
            pd_ = _parse_duration(head, story)
            if pd_ is not None:
                return {
                    "status": "OUT", "back": (when + dt.timedelta(days=pd_["total_days"])).date(),
                    "reeval_date": (when + dt.timedelta(days=pd_["base_days"])).date() if pd_["is_reeval"] else None,
                    "when": when, "reeval": pd_["is_reeval"], "is_at_least": pd_["is_at_least"],
                    "inj_type": pd_["inj_type"], "extra_days": pd_["extra_days"],
                    "p": pd_["p"], "k_post": pd_["k_post"],
                }
        # anything else (game recaps, trade notes) says nothing about injuries
    return pending_out


_WD = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_TARGET = re.compile(
    r"\b(?P<verb>targeting|targets|aiming (?:for|at)|aims for|hopes? to (?:return|play)|hoping to (?:return|play)|"
    r"expected to (?:return|play|be available|make (?:his|her) return)|could return|may return|might return|"
    r"(?:return|play|be back)(?:s)? as (?:soon|early) as|on track to (?:return|play)|"
    r"set to (?:return|play|make (?:his|her) return)|will (?:return|play|make (?:his|her) return)|"
    r"cleared (?:to play|to return|for)|available|probable|in line to (?:return|play))\b"
    r"[^.;]{0,40}?\b(?P<day>monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b")
_NEXT_WEEK = re.compile(r"\b(targeting|expected|could|hopes?|aiming|on track|set)\b[^.;]{0,40}\b(return|back|play)\w*"
                        r"[^.;]{0,20}\bnext week\b")


def _target_p(verb):
    v = verb.lower()
    if v.startswith(("will", "set to", "cleared", "available", "probable")):
        return 0.9
    if "as soon" in v or "as early" in v or v.startswith(("could", "may", "might")):
        return 0.55
    return 0.7  # targeting, expected, hopes, on track, in line


_H_NEAR_RETURN = re.compile(
    r"\b(cleared for (?:controlled )?contact|full[- ]contact|participated in (?:team |full |g[- ]league )?(?:practice|scrimmage)|"
    r"nearing a return|close to (?:a )?return|return is imminent|upgraded to (?:doubtful|questionable|probable)|"
    r"listed as questionable|questionable for|probable for|game-time decision)\b"
)
_H_UPGRADE_TAG = re.compile(r"\b(upgraded to (?:doubtful|questionable|probable)|cleared for (?:controlled )?contact|"
                            r"full[- ]contact|questionable for|probable for|game-time decision)\b")


def news_return(items, now, lookback_days=10):
    """When the news says an injured player is due back. Evaluates items strictly newest-first so a fresh
    re-evaluation/injury timeline is never overridden by an older pre-injury 'available Wednesday' item.
    Adds an injury-type-aware post-reeval buffer (e.g., +7d hamstring/calf, +10d knee/foot/back, +5d ankle).
    Recognizes recent 'upgraded to doubtful/questionable' or 'cleared for contact' items as near-return."""
    today = now.date()
    seen_out = False
    near_ret = None
    recent_items = [x for x in items if x[0] <= now and (now - x[0]).days <= 21]
    doubtful_when = max((w_ for w_, h_, _ in recent_items
                         if (now - w_).days <= 4 and re.search(r"\bdoubtful\b", h_)), default=None)
    has_contact_clear = any((now - w_).days <= 12 and re.search(r"cleared for (?:controlled )?contact|full[- ]contact", h_ + " " + s_[:260])
                            for w_, h_, s_ in recent_items)
    if doubtful_when is not None and has_contact_clear:
        near_ret = {
            "back": today + dt.timedelta(days=2),
            "p": 0.50, "k_post": 2.0,
            "how": "cleared for contact & listed doubtful (from news)",
            "when": doubtful_when, "headline": recent_items[0][1], "kind": "near_return",
            "contact_combo": True,
        }
    for when, head, story in recent_items:
        age_days = (now - when).days
        # Track recent near-return signals (contact clearance, upgraded to doubtful/questionable) BEFORE
        # long_out so a headline like "(fracture) upgraded to doubtful" isn't stuck as indefinite long_out.
        # Guard with `not seen_out` so an older questionable/doubtful note never overrides newer OUT news.
        if not seen_out and age_days <= 7 and near_ret is None and not _H_SEASON.search(head) and not _H_SEASON.search(story[:300]):
            txt_nr = head + " " + story[:260]
            m_up = _H_UPGRADE_TAG.search(head)
            m_nr = _H_NEAR_RETURN.search(txt_nr) if not _STAT_SENT.search(head) else None
            if m_up or (m_nr and age_days <= 4):
                tag = (m_up or m_nr).group(0).lower()
                is_q = any(k in tag for k in ("questionable", "probable", "game-time"))
                d_off = 1 if "probable" in tag else (2 if is_q else 3)
                p_nr = 0.75 if "probable" in tag else (0.55 if is_q else 0.50)
                near_ret = {
                    "back": max(today, when.date() + dt.timedelta(days=d_off)),
                    "p": p_nr, "k_post": 2.0,
                    "how": f"{tag} (from news)", "when": when,
                    "headline": head, "kind": "near_return",
                }
                if m_up:
                    return near_ret
        if _is_long_injury(head, story):
            if _H_SEASON.search(head) or _H_SEASON.search(story[:300]):
                return {"back": today + dt.timedelta(days=180), "p": 0.0,
                        "how": "out for the season (from news)", "when": when,
                        "headline": head, "kind": "season_out"}
            # Allow a clearly NEWER 'upgraded to doubtful / cleared for contact' headline to supersede an older
            # long-injury/fracture note (e.g. Caleb Wilson 11/11 fracture -> 12/22 doubtful).
            if near_ret is not None and ((near_ret.get("contact_combo") and near_ret["when"] >= when)
                                         or (near_ret["when"] - when).days >= 3):
                return near_ret
            return {"back": None, "p": None,
                    "how": "long-term / indefinite injury (from news)", "when": when,
                    "headline": head, "kind": "long_out"}  # never fall back to stale targets or short_out
        # 1) Check for a stated duration / re-evaluation timeline on this item FIRST (newest wins!)
        if _H_OUT.search(head) or (_INJ_SENT.search(head) and not _STAT_SENT.search(head)) \
                or (_H_BACK.search(head) and _H_NOT_BACK.search(head)):
            pd_ = _parse_duration(head, story)
            if pd_ is not None:
                est_back = (when + dt.timedelta(days=pd_["total_days"])).date()
                if est_back > today:
                    # If a clearly NEWER headline upgraded him to doubtful/questionable/contact clearance
                    # (e.g. "ahead of schedule"), prefer that over the older re-eval estimate.
                    if near_ret is not None and ((near_ret.get("contact_combo") and near_ret["when"] >= when)
                                                 or (near_ret["when"] - when).days >= 3):
                        return near_ret
                    is_reeval = pd_["is_reeval"]
                    rd = (when + dt.timedelta(days=pd_["base_days"])).date() if is_reeval else None
                    how = (f"re-eval {rd.month}/{rd.day} + {pd_['extra_days']}d {pd_['inj_type']} buffer"
                           if is_reeval else (f"at-least timeline + {pd_['extra_days']}d {pd_['inj_type']} buffer"
                                             if pd_["is_at_least"] and pd_["extra_days"] > 0 else "timeline in the news"))
                    return {
                        "back": est_back, "reeval_date": rd, "p": pd_["p"], "k_post": pd_["k_post"],
                        "how": how, "when": when, "headline": head,
                        "kind": "reeval" if is_reeval else "timeline",
                        "inj_type": pd_["inj_type"], "extra_days": pd_["extra_days"],
                    }
            seen_out = True  # newer news says he's out; block older pre-injury 'available Wednesday' items
            # Still allow a target day INSIDE this same item (e.g., "out Tuesday, targeting Thursday")
            if age_days <= lookback_days:
                sents = [s_ for s_ in re.split(r"(?<=[.!?])\s+", story)[:4] if not _STAT_SENT.search(s_) or _TARGET.search(s_)]
                for t in [head] + sents:
                    m = _TARGET.search(t)
                    if m and re.search(r"\b(won't|will not|not|unlikely|doubtful|isn't|is not|no longer)\b",
                                       t[max(0, m.start() - 25):m.start("day")]):
                        m = None
                    if m:
                        wd = _WD.index(m.group("day"))
                        d = when.date() + dt.timedelta(days=(wd - when.weekday()) % 7)
                        if d == when.date() and when.hour >= 18:
                            d += dt.timedelta(days=7)
                        if d >= today:
                            return {"back": d, "p": _target_p(m.group("verb")),
                                    "how": f"{m.group('verb')} {m.group('day').title()}",
                                    "when": when, "headline": head, "kind": "target"}
                    if _NEXT_WEEK.search(t):
                        d = when.date() + dt.timedelta(days=7 - when.weekday())
                        if d >= today:
                            return {"back": d, "p": 0.6, "how": "targeting next week",
                                    "when": when, "headline": head, "kind": "target"}
            continue
        # 2) Only inspect "back" / weekday target items if NO newer OUT item has superseded them
        if seen_out and _H_BACK.search(head) and not _H_NOT_BACK.search(head) and not _H_OUT.search(head):
            break  # reached a prior clearance; anything older belongs to a previous, resolved injury
        if not seen_out and age_days <= lookback_days:
            if _H_BACK.search(head) and not _H_NOT_BACK.search(head) and not _H_OUT.search(head) \
                    and not _TARGET.search(head):
                return {"back": None, "p": None, "how": "back per the news", "when": when, "headline": head}
            sents = [s_ for s_ in re.split(r"(?<=[.!?])\s+", story)[:4] if not _STAT_SENT.search(s_) or _TARGET.search(s_)]
            for t in [head] + sents:
                m = _TARGET.search(t)
                if m and re.search(r"\b(won't|will not|not|unlikely|doubtful|isn't|is not|no longer)\b",
                                   t[max(0, m.start() - 25):m.start("day")]):
                    m = None
                if m:
                    wd = _WD.index(m.group("day"))
                    d = when.date() + dt.timedelta(days=(wd - when.weekday()) % 7)
                    if d == when.date() and when.hour >= 18:
                        d += dt.timedelta(days=7)
                    if d < today:
                        break
                    return {"back": d, "p": _target_p(m.group("verb")),
                            "how": f"{m.group('verb')} {m.group('day').title()}",
                            "when": when, "headline": head, "kind": "target"}
                if _NEXT_WEEK.search(t):
                    d = when.date() + dt.timedelta(days=7 - when.weekday())
                    if d >= today:
                        return {"back": d, "p": 0.6, "how": "targeting next week",
                                "when": when, "headline": head, "kind": "target"}
    return near_ret


# ----------------------------------------------------------------------------- projection checks
# Everything here is measured from this season's games, replayed in order: a projection for a game only uses
# games before it, and every adjustment is fitted on earlier weeks and judged on the next one.
POS_GROUP = {1: "G", 2: "G", 3: "F", 4: "F", 5: "C"}
GROUP_NAME = {"G": "guards", "F": "forwards", "C": "centers"}
OPP_CLIP = (0.88, 1.12)
PPM_HALF_LIFE = 20                 # points per minute changes slowly: long memory
MIN_VARIANTS = [(3, 1.0), (5, 1.0), (8, 1.0), (3, 0.5), (5, 0.5), (8, 0.5)]  # (minutes half-life, weight on minutes)
SHRINK_K = [3, 6, 10, 20]          # games' worth of replacement level added to a new player's own average
STAR = 35.0                        # "star" for back-to-back rest


# ---- shooting luck, age and return-from-injury helpers
SHOT_LG = (0.54, 0.36, 0.78)       # league 2-point, 3-point and free-throw percentages
SHOT_K = (200.0, 350.0, 100.0)     # attempts' worth of league average mixed into each player's percentage
LAST_SHOT_WEIGHT = 0.75            # last season's attempts count this much (role, shot diet and age change)
SH_IDS = ("13", "14", "17", "18", "15", "16")  # FGM FGA 3PM 3PA FTM FTA
BOX_IDS = ("0", "6", "3", "2", "1", "11", "13", "14", "17", "18", "15", "16", "40", "42")  # PTS REB AST STL BLK TO FGM FGA 3PM 3PA FTM FTA MIN GP
POS_SLOT_NAMES = {0: "PG", 1: "SG", 2: "SF", 3: "PF", 4: "C"}
DEF_POS_NAMES = {1: "PG", 2: "SG", 3: "SF", 4: "PF", 5: "C"}
RAMP_MIN_OUT = 4                   # straight team games missed before the return ramp applies


def shot_stats(st):
    st = st or {}
    return tuple(float(st.get(k, 0) or 0) for k in SH_IDS)


def box_stats(st):
    """Extract compact boxscore tuple: (pts, reb, ast, stl, blk, to, fgm, fga, tpm, tpa, ftm, fta, min, gp)."""
    st = st or {}
    return tuple(float(st.get(k, 0) or 0) for k in BOX_IDS)


def format_slots(eligible, default_pos=None):
    """Readable NBA position eligibility string like 'PG/SG' from ESPN eligibleSlots."""
    pos = [POS_SLOT_NAMES[s] for s in sorted(set(eligible or ())) if s in POS_SLOT_NAMES]
    if pos:
        return "/".join(pos)
    return DEF_POS_NAMES.get(default_pos, "")


def shot_values(settings):
    """Fantasy points between a make and a miss for a 2, a 3 and a free throw, from the league's scoring."""
    v = {str(i.get("statId")): float(i.get("points", 0)) for i in
         ((settings or {}).get("scoringSettings") or {}).get("scoringItems") or []}
    if not v:
        return (4.0, 6.0, 2.0)
    pts, fgm, tpm, ftm = v.get("0", 0.0), v.get("13", 0.0), v.get("17", 0.0), v.get("15", 0.0)
    return (2 * pts + fgm, 3 * pts + fgm + tpm, pts + ftm)


def true_pcts(tot, last):
    """True-talent 2P%, 3P%, FT%: this season's makes and attempts plus last season's (weighted), plus
    league average. tot/last = (fgm, fga, 3pm, 3pa, ftm, fta)."""
    l_ = last or (0,) * 6
    w = LAST_SHOT_WEIGHT
    m = (tot[0] - tot[2] + w * (l_[0] - l_[2]), tot[2] + w * l_[2], tot[4] + w * l_[4])
    a = (tot[1] - tot[3] + w * (l_[1] - l_[3]), tot[3] + w * l_[3], tot[5] + w * l_[5])
    return tuple((m[i] + SHOT_K[i] * SHOT_LG[i]) / (max(0.0, a[i]) + SHOT_K[i]) for i in range(3))


def luck_deltas(S, pc, sv):
    """Points each game would gain (+) or lose (-) if he had shot his true percentages. S: (n, 6) array."""
    S = np.asarray(S, dtype=float).reshape(-1, 6)
    m2, a2 = S[:, 0] - S[:, 2], S[:, 1] - S[:, 3]
    return sv[0] * (a2 * pc[0] - m2) + sv[1] * (S[:, 3] * pc[1] - S[:, 2]) + sv[2] * (S[:, 5] * pc[2] - S[:, 4])


AGE_CURVE = {19: 0.12, 20: 0.11, 21: 0.10, 22: 0.07, 23: 0.05, 24: 0.03, 25: 0.02, 26: 0.0, 27: 0.0, 28: -0.01,
             29: -0.02, 30: -0.03, 31: -0.04, 32: -0.05, 33: -0.06, 34: -0.08}


def age_change(age):
    """Typical change in fantasy points per game from last season to this one, by current age."""
    if age is None:
        return 0.0
    a = int(age)
    return AGE_CURVE.get(a, 0.12 if a < 19 else -0.10)


def load_ages(offline=None, path=None, max_days=7, log=print):
    """Each NBA player's age, from ESPN's public team rosters (same ids as fantasy). Saved for a week."""
    path = path or os.path.join(HERE, ".ages.json")
    if offline:
        f = os.path.join(offline, "ages.json")
        if not os.path.exists(f):
            return {}
        with open(f) as fh:
            return {int(k): v for k, v in json.load(fh).items()}
    try:
        with open(path) as f:
            c = json.load(f)
        if (dt.date.today() - dt.date.fromisoformat(c["date"])).days < max_days and c.get("ages"):
            return {int(k): v for k, v in c["ages"].items()}
    except Exception:  # noqa: BLE001
        c = None
    ages = {}
    try:
        import requests
        for t in range(1, 31):
            r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{t}/roster", timeout=15)
            if r.ok:
                for a in r.json().get("athletes") or []:
                    if a.get("age") is not None:
                        ages[int(a["id"])] = a["age"]
    except Exception as e:  # noqa: BLE001
        log(f"  (couldn't get player ages: {e})")
    if ages:
        try:
            with open(path, "w") as f:
                json.dump({"date": dt.date.today().isoformat(), "ages": ages}, f)
        except OSError:
            pass
        return ages
    return {int(k): v for k, v in (c or {}).get("ages", {}).items()}


def adjusted_inputs(M, p, S, pts, j=None, alpha=None, age_on=None):
    """Points per game with shooting luck taken out (share set by shooting_regression), using only the first j
    games for the true percentages, and last season's average adjusted the same way and for age.
    Returns (adjusted points array, adjusted last-season average or None, recency info dict)."""
    j = len(pts) if j is None else j
    if alpha is None:
        alpha = float(M.cfg.get("shooting_regression", 0.75) or 0.0)
    if age_on is None:
        age_on = bool(M.cfg.get("age_adjustment", True))
    pts = np.asarray(pts[:j], dtype=float)
    has_last = p["last_avg"] is not None and p["last_gp"] >= 10
    la = p["last_avg"] if has_last else None
    S = np.asarray(S, dtype=float).reshape(-1, 6)[:j]
    if alpha > 0 and (S.sum() > 0 or p.get("last_sh")):
        sv = getattr(M, "shot_val", (4.0, 6.0, 2.0))
        pc = true_pcts(S.sum(axis=0) if len(S) else (0,) * 6, p.get("last_sh"))
        d = luck_deltas(S, pc, sv) if len(S) else np.zeros(0)
        pts = pts + alpha * d
        if la is not None and p.get("last_sh"):
            la = la + alpha * float(luck_deltas(np.array(p["last_sh"]), pc, sv)[0]) / p["last_gp"]
    if la is not None and age_on:
        la *= 1 + age_change(p.get("age"))
    return pts, la


def _wts(j, h):
    return 0.5 ** ((j - 1 - np.arange(j)) / h)


RECENCY_SHRINK = 20.0   # games' worth of shrinkage on recent-form shift (points-only fallback)
LAST_GP_HALF = 15.0     # last-season games at which last season earns half of prior_weight_games
MIN_HALF_LIFE = 4.0     # fast half-life for sticky rotation-minutes shifts
MIN_RECENCY_SHRINK = 4.0  # light shrinkage on recent minutes deviation
MIN_MARGINAL_EFF = 0.85 # marginal efficiency of extra minutes vs. season luck-adjusted pts/min
EFF_RECENCY_SHRINK = 35.0  # heavy shrinkage on noisy per-minute efficiency shifts
TM_PRIOR_ALPHA = 0.65   # fraction of vacated minutes absorbed by tracked rotation teammates
TM_PRIOR_MIN_P = 0.25   # max p_play(q) for low-sample (<3 games without) prior boost to trigger


def _pos_sim(pos_p, pos_q):
    """Positional proximity between ESPN defaultPositionId values (1=PG..5=C)."""
    if not pos_p or not pos_q:
        return 0.4
    d = abs(int(pos_p) - int(pos_q))
    if d == 0:
        return 1.0
    if d == 1:
        return 0.5
    if d == 2:
        return 0.15
    return 0.0


def injury_exit_mask(played, mins_arr, team_games, before_sp):
    """Identify verified in-game injury exits that the player has already proven recovery from:
    1) Played < 50% of median minutes (when median >= 18 min),
    2) Missed the very next team game strictly before `before_sp`, AND
    3) Has since played >= 1 full game back at >= 80% of normal minutes (so 1st-game-back rust is preserved).
    Returns boolean numpy array of length len(played)."""
    n = len(played)
    exits = np.zeros(n, dtype=bool)
    if n < 4 or not team_games:
        return exits
    med_m = float(np.median(mins_arr))
    if med_m < 18.0:
        return exits
    pset = set(played)
    tg = sorted(team_games)
    cand = []
    for i, sp in enumerate(played):
        if mins_arr[i] >= 0.50 * med_m:
            continue
        nxt = next((g for g in tg if sp < g < before_sp), None)
        if nxt is not None and nxt not in pset:
            cand.append(i)
    if not cand:
        return exits
    ok_mask = np.ones(n, dtype=bool)
    for i in cand:
        ok_mask[i] = False
    med_ok = float(np.median(mins_arr[ok_mask])) if ok_mask.any() else med_m
    for i in cand:
        if any(mins_arr[k] >= 0.80 * med_ok for k in range(i + 1, n)):
            exits[i] = True
    return exits


def ros_outlier_mask(played, mins_arr, team_games, before_sp):
    """Identify transient injury-distorted games that should not depress a player's long-term ROS/trade baseline:
    1) Verified injury exits (including unrecovered ones): played <= 55% of median minutes (when median >= 18)
       and missed >= 2 consecutive team games strictly before `before_sp`, OR already flagged by injury_exit_mask;
    2) 1st-game-back ramp/rust games: missed >= 4 team games since the prior played game and played < 80% of
       normal minutes on return."""
    n = len(played)
    exits = injury_exit_mask(played, mins_arr, team_games, before_sp).copy()
    if n < 4 or not team_games:
        return exits
    med_m = float(np.median(mins_arr))
    if med_m < 18.0:
        return exits
    pset = set(played)
    tg = sorted(g for g in team_games if g < before_sp)
    for i, sp in enumerate(played):
        if mins_arr[i] <= 0.55 * med_m:
            after = [g for g in tg if g > sp]
            if len(after) >= 2 and after[0] not in pset and after[1] not in pset:
                exits[i] = True
    ok_mask = ~exits
    med_ok = float(np.median(mins_arr[ok_mask])) if ok_mask.any() else med_m
    for i in range(1, n):
        if exits[i]:
            continue
        prev_sp, sp = played[i - 1], played[i]
        missed_between = sum(1 for g in tg if prev_sp < g < sp and g not in pset)
        if missed_between >= 4 and mins_arr[i] < 0.80 * med_ok:
            exits[i] = True
    return exits


def effective_prior_games(k, last_gp, has_last, k_new=0.0):
    """Prior precision in games: scales k by last-season sample size for veterans, or uses k_new for new players."""
    if has_last:
        lgp = max(0.0, float(last_gp or 0.0))
        return float(k) * lgp / (lgp + LAST_GP_HALF)
    return float(k_new)


def bayes_projection(pts, H, k, la=None, last_gp=0, k_new=0.0, repl=30.0, k_rec=RECENCY_SHRINK, mins=None):
    """Two-stage Bayesian projection without double-counting this season:
    1) Season talent posterior: blend n games this season (sa) with last season (la, weighted by
       k_pr = k * last_gp / (last_gp + 15)), or with replacement level (weight k_new) when no last season.
    2) Recent role shift: when `mins` is supplied (n >= 3 and H is not None), decouple sticky rotation
       minutes (fast half-life MIN_HALF_LIFE, light shrinkage MIN_RECENCY_SHRINK) from noisy per-minute
       efficiency (half-life H, heavy shrinkage EFF_RECENCY_SHRINK); otherwise fall back to shrunk PPG shift.
    Returns (mean, mu_season, k_pr, m, weff)."""
    n = len(pts)
    has_last = la is not None and (last_gp or 0) >= 10
    k_pr = effective_prior_games(k, last_gp, has_last, k_new)
    if n == 0:
        base = float(la) if has_last else float(repl if k_new > 0 else 22.0)
        return base, base, k_pr, 0.0, 0.0
    sa = float(np.mean(pts))
    w = np.ones(n) if H is None else _wts(n, H)
    W = float(w.sum())
    m = float((w @ pts) / W)
    weff = float(W * W / (w @ w))
    if has_last:
        mu_season = (n * sa + k_pr * float(la)) / (n + k_pr)
    elif k_new > 0:
        mu_season = (n * sa + k_pr * float(repl)) / (n + k_pr)
    else:
        mu_season = sa
    if H is None:
        return float(mu_season), float(mu_season), float(k_pr), m, weff
    if mins is not None and len(mins) == n and n >= 3:
        m_arr = np.asarray(mins, dtype=float)
        tot_min = float(m_arr.sum())
        if tot_min > 0.0:
            sa_min = tot_min / n
            adj_ppm = float(np.sum(pts)) / tot_min
            wm = _wts(n, MIN_HALF_LIFE)
            Wm = float(wm.sum())
            weff_m = float(Wm * Wm / (wm @ wm))
            d_min = float((wm @ m_arr) / Wm) - sa_min
            min_s = (weff_m / (weff_m + MIN_RECENCY_SHRINK)) * d_min
            min_delta = MIN_MARGINAL_EFF * min_s * adj_ppm
            ppm_rec = float((w @ pts) / max(1.0, float(w @ m_arr)))
            eff_delta = (weff / (weff + EFF_RECENCY_SHRINK)) * (ppm_rec - adj_ppm) * max(1.0, sa_min + min_s)
            return max(0.0, float(mu_season + min_delta + eff_delta)), float(mu_season), float(k_pr), m, weff
    mean = mu_season + (weff / (weff + k_rec)) * (m - sa)
    return float(mean), float(mu_season), float(k_pr), m, weff


def points_projection(pts, H, k, prior):
    """Legacy wrapper: recency-weighted average blended with a prior."""
    w = _wts(len(pts), H)
    W = w.sum()
    m = float(w @ pts / W)
    weff = float(W * W / (w @ w))
    return (weff * m + k * prior) / (weff + k)


def minutes_projection(pts, mins, k, prior, hm):
    """Projected minutes (recency half-life hm games) times points per minute (half-life 20 games, blended
    with the prior's points per minute, k games' worth)."""
    w = _wts(len(mins), hm)
    mhat = float(w @ mins / w.sum())
    wp = _wts(len(mins), PPM_HALF_LIFE)
    mbar = max(1.0, float(mins.mean()))
    ppm = (float(wp @ pts) + k * prior) / (float(wp @ mins) + k * mbar)
    return mhat * ppm


def proj_col(choice):
    return "p_points" if choice == "points" else f"m_{choice[0]}_{choice[1]}"


def pregame_rows(M, min_prior=3, choice=None):
    """Every past game with the projections the model would have made before it (earlier games only): the
    points method and each minutes-based variant. Columns: pid, sp, a (points scored), opp, g (position group),
    b2b (second night of a back-to-back), p_points, m_<half-life>_<weight>..., and b = the method in use."""
    H, k = M.cfg["recency_half_life_games"], M.cfg["prior_weight_games"]
    choice = choice or getattr(M, "proj_choice", "points")
    opp_team = getattr(M, "opp_team", {}) or {}
    R = float(getattr(M, "repl", 30.0))
    k0 = getattr(M, "shrink_k", 0)
    cols = {c: [] for c in ["pid", "sp", "a", "opp", "g", "b2b", "new", "p_points"] + [proj_col(v) for v in MIN_VARIANTS]
            + [f"s_{x}" for x in SHRINK_K]}
    for p in M.P.values():
        lg = sorted((s_, l["pts"], l["min"], l.get("sh", (0,) * 6)) for s_, l in p["logs"].items()
                    if l["min"] > 0 and s_ < M.cur_sp)
        if len(lg) <= min_prior:
            continue
        pts_raw = np.array([x[1] for x in lg], dtype=float)
        mins = np.array([x[2] for x in lg], dtype=float)
        S = np.array([x[3] for x in lg], dtype=float)
        has_last = p["last_avg"] is not None and p["last_gp"] >= 10
        lgp = p["last_gp"] if has_last else 0
        grp = POS_GROUP.get(p.get("pos"), "F")
        tg = M.games.get(p["team"], ())
        for j in range(min_prior, len(lg)):
            sp = lg[j][0]
            pts, la = adjusted_inputs(M, p, S, pts_raw, j)
            pp, mu_s, k_pr, _, _ = bayes_projection(pts[:j], H, k, la if has_last else None, lgp, k_new=k0, repl=R, mins=mins[:j])
            prior_m = la if has_last else mu_s
            k_m = k_pr if has_last else k
            pts = np.concatenate([pts, pts_raw[j:]])  # later games aren't used above; keeps indexing simple
            cols["pid"].append(p["id"]), cols["sp"].append(sp), cols["a"].append(pts_raw[j])
            cols["opp"].append(opp_team.get((p["team"], sp))), cols["g"].append(grp)
            cols["b2b"].append((sp - 1) in tg), cols["new"].append(not has_last), cols["p_points"].append(pp)
            for x in SHRINK_K:
                cols[f"s_{x}"].append(pp if has_last else bayes_projection(pts[:j], H, k, None, 0, k_new=x, repl=R, mins=mins[:j])[0])
            for hm, wt in MIN_VARIANTS:
                mp = minutes_projection(pts[:j], mins[:j], k_m, prior_m, hm)
                cols[proj_col((hm, wt))].append(wt * mp + (1 - wt) * pp)
    df = pd.DataFrame(cols)
    df["b"] = df[proj_col(choice)] if len(df) else []
    return df


def _cluster_t(d, pid):
    """t statistic of the mean of d, averaging per player first (a player's games aren't independent)."""
    per = pd.Series(d).groupby(np.asarray(pid)).mean()
    return float(per.mean() / (per.std(ddof=1) / np.sqrt(len(per)))) if len(per) > 2 and per.std() > 0 else 0.0


def projection_method_check(df, rel_proj=25.0, min_games=300):
    """Points method versus each minutes-based variant, on every game projected 25+ (by the points method).
    'helps' = the best variant's typical miss is 0.05+ points smaller and that holds across players (t >= 2)."""
    if len(df) == 0:
        return None
    rel = (df.p_points >= rel_proj).values
    if rel.sum() < min_games:
        return None
    y, pid = df.a.values[rel], df.pid.values[rel]
    base = df.p_points.values[rel]
    rmse = lambda pr: float(np.sqrt(((y - pr) ** 2).mean()))
    rows = [{"method": "Points (current)", "rmse": rmse(base), "gain": 0.0, "t": 0.0, "choice": "points"}]
    for v in MIN_VARIANTS:
        pr = df[proj_col(v)].values[rel]
        rows.append({"method": (f"Minutes × points per minute (minutes half-life {v[0]} games)" if v[1] == 1 else
                                f"Half points, half minutes-based (minutes half-life {v[0]} games)"),
                     "rmse": rmse(pr), "gain": rmse(base) - rmse(pr),
                     "t": _cluster_t((y - base) ** 2 - (y - pr) ** 2, pid), "choice": v})
    tab = pd.DataFrame(rows)
    best = tab.iloc[1:].sort_values("rmse").iloc[0]
    return {"table": tab, "best": best["choice"], "gain": float(best["gain"]), "t": float(best["t"]),
            "helps": bool(best["gain"] >= 0.05 and best["t"] >= 2.0), "n": int(rel.sum()),
            "players": int(len(set(pid)))}


def shrink_check(df, rel_proj=20.0, min_games=150):
    """Players with no usable last season are projected from this season alone, so a hot start counts at
    face value. Test pulling their average toward replacement level by k games' worth, on their games
    projected 20+ (the free agents a planner would pick). 'helps' = 0.05+ points better and t >= 2."""
    if len(df) == 0 or "new" not in df:
        return None
    sub = df[df.new & (df.p_points >= rel_proj)]
    if len(sub) < min_games:
        return {"n": int(len(sub)), "helps": False, "best": 0, "table": None, "gain": 0.0, "t": 0.0,
                "players": int(sub.pid.nunique()) if len(sub) else 0}
    y, base, pid = sub.a.values, sub.p_points.values, sub.pid.values
    rmse = lambda pr: float(np.sqrt(((y - pr) ** 2).mean()))
    rows = [{"pull_games": 0, "rmse": rmse(base), "bias": float((y - base).mean()), "gain": 0.0, "t": 0.0}]
    for x in SHRINK_K:
        pr = sub[f"s_{x}"].values
        rows.append({"pull_games": x, "rmse": rmse(pr), "bias": float((y - pr).mean()), "gain": rmse(base) - rmse(pr),
                     "t": _cluster_t((y - base) ** 2 - (y - pr) ** 2, pid)})
    tab = pd.DataFrame(rows)
    best = tab.iloc[1:].sort_values("rmse").iloc[0]
    return {"table": tab, "best": int(best["pull_games"]), "gain": float(best["gain"]), "t": float(best["t"]),
            "helps": bool(best["gain"] >= 0.05 and best["t"] >= 2.0), "n": int(len(sub)),
            "players": int(len(set(pid)))}


def fit_opponents(df, min_proj=15.0, min_rows=300):
    """How much more (or less) than projected players scored against each team, overall and by position group.
    Raw ratios are shrunk toward 1 by how much of their spread is real rather than chance (empirical Bayes):
    a team's factor keeps tau² / (tau² + its sampling variance) of its raw difference."""
    df = df[(df.b >= min_proj) & df.opp.notna()]
    if len(df) < min_rows:
        return None
    df = df.assign(b2=df.b ** 2)
    s2 = float(((df.a - df.b) ** 2).sum() / df.b2.sum())  # relative variance of one game around its projection
    f_all = df.a.sum() / df.b.sum()
    T = df.groupby("opp").agg(a=("a", "sum"), b=("b", "sum"), b2=("b2", "sum"), n=("a", "size"))
    T["raw"] = T.a / T.b / f_all
    T["v"] = s2 * T.b2 / T.b ** 2
    tau2 = max(0.0, float(T.raw.var(ddof=1) - T.v.mean())) if len(T) > 2 else 0.0
    T["f"] = (1 + tau2 / (tau2 + T.v) * (T.raw - 1)).clip(*OPP_CLIP)
    tot_g = df.groupby("g").agg(a=("a", "sum"), b=("b", "sum"))
    f_g = tot_g.a / tot_g.b
    G = df.groupby(["opp", "g"]).agg(a=("a", "sum"), b=("b", "sum"), b2=("b2", "sum"), n=("a", "size"))
    oi, gi = G.index.get_level_values("opp"), G.index.get_level_values("g")
    G["rel"] = (G.a / G.b / f_g.reindex(gi).values) / T.raw.reindex(oi).values  # vs that team's overall effect
    G["v"] = s2 * G.b2 / G.b ** 2
    tau2g = max(0.0, float(G.rel.var(ddof=1) - G.v.mean())) if len(G) > 2 else 0.0
    G["f"] = (T.f.reindex(oi).values * (1 + tau2g / (tau2g + G.v) * (G.rel - 1))).clip(*OPP_CLIP)
    return {"team": T.f.to_dict(), "group": G.f.to_dict(), "table": T, "gtable": G,
            "tau": float(np.sqrt(tau2)), "tau_g": float(np.sqrt(tau2g)), "n": int(len(df))}


def opp_reliability(df, min_proj=15.0):
    """Measure every team's effect twice, from alternate days, and correlate the two (30 teams)."""
    a, b = fit_opponents(df[df.sp % 2 == 0], min_proj), fit_opponents(df[df.sp % 2 == 1], min_proj)
    if not a or not b:
        return None
    j = a["table"][["raw"]].join(b["table"][["raw"]], lsuffix="_a", rsuffix="_b", how="inner")
    if len(j) < 10:
        return None
    r = float(np.corrcoef(j.raw_a, j.raw_b)[0, 1])
    return {"r": r, "teams": int(len(j))}


def fit_b2b(df, min_proj=15.0, min_rows=300):
    """Points on the second night of a back-to-back versus other nights, relative to projection. The raw
    ratio is shrunk toward 1 (James-Stein: keep 1 - variance / squared difference of it)."""
    df = df[df.b >= min_proj]
    on, off = df[df.b2b], df[~df.b2b]
    if len(on) < 100 or len(off) < min_rows:
        return None
    s2 = float(((df.a - df.b) ** 2).sum() / (df.b ** 2).sum())
    raw = (on.a.sum() / on.b.sum()) / (off.a.sum() / off.b.sum())
    v = s2 * float((on.b ** 2).sum()) / float(on.b.sum()) ** 2
    shrink = max(0.0, 1 - v / max((raw - 1) ** 2, 1e-12))
    return {"raw": float(raw), "f": float(np.clip(1 + shrink * (raw - 1), 0.9, 1.05)), "n": int(len(on)),
            "se": float(np.sqrt(v))}


def walk_forward(df, factor_fn, min_proj=15.0, rel_proj=25.0, step=7, min_train=600):
    """Replay the season a week at a time: factor_fn(earlier games) returns a function giving each game's
    factor; apply it to the next week's projections and compare both versions with what players scored.
    'helps' = the typical miss on games projected 25+ shrank by 0.02+ points and that held across players
    (t >= 2). On simulated seasons with no real effect this switches on about 3% of the time."""
    df = df[df.b >= min_proj].sort_values("sp")
    if len(df) <= min_train + 200:
        return None
    sps = df.sp.values
    start = int(sps[min_train])
    parts = []
    for d0 in range(start, int(sps[-1]) + 1, step):
        blk = df[(df.sp >= d0) & (df.sp < d0 + step)]
        if len(blk):
            f = factor_fn(df[df.sp < d0])
            parts.append(blk.assign(adj=blk.b * (f(blk) if f else 1.0)))
    if not parts:
        return None
    r = pd.concat(parts)
    y, base, adj, pid = r.a.values, r.b.values, r.adj.values, r.pid.values
    rel = base >= rel_proj
    if rel.sum() < 200:
        return None
    rmse = lambda pr, m: float(np.sqrt(((y[m] - pr[m]) ** 2).mean()))
    t = _cluster_t(((y - base) ** 2 - (y - adj) ** 2)[rel], pid[rel])
    fac = adj / base
    corr = float(np.corrcoef(fac[rel], (y / base)[rel])[0, 1]) if fac[rel].std() > 0 else 0.0
    out = {"n": int(rel.sum()), "players": int(len(set(pid[rel]))), "rmse_base": rmse(base, rel),
           "rmse_adj": rmse(adj, rel), "t": t, "corr": corr, "first_day": start}
    out["gain"] = out["rmse_base"] - out["rmse_adj"]
    out["helps"] = out["gain"] >= 0.02 and t >= 2.0
    return out


def _opp_factor_fn(train):
    fit = fit_opponents(train)
    if not fit:
        return None
    return lambda blk: np.array([fit["group"].get((o, g), fit["team"].get(o, 1.0)) for o, g in zip(blk.opp, blk.g)])


def _b2b_factor_fn(train):
    fit = fit_b2b(train)
    if not fit:
        return None
    return lambda blk: np.where(blk.b2b.values, fit["f"], 1.0)


def opponent_check(df, **kw):
    return walk_forward(df[df.opp.notna()], _opp_factor_fn, **kw)


def b2b_check(df, **kw):
    return walk_forward(df, _b2b_factor_fn, **kw)


# ---- chance of playing
def _logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def avail_features(p, h, b2b, star):
    """Recalibration inputs: the model's chance (as log-odds), whether the game is 2+ days out, and
    back-to-back second nights (separately for stars, who are rested more)."""
    x = _logit(np.asarray(p, float))
    h2 = (np.asarray(h) >= 2).astype(float)
    b = np.asarray(b2b, float)
    s = np.asarray(star, float)
    return np.column_stack([np.ones_like(x), x, h2, x * h2, b, b * s])


AVAIL_W0 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])  # no change


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_logistic(X, y, lam=2.0, iters=50):
    """Logistic regression shrunk toward 'no change' (AVAIL_W0) with a ridge penalty and backtracking line search."""
    w = AVAIL_W0.copy()
    P = lam * np.eye(X.shape[1])

    def loss(wv):
        z = np.clip(X @ wv, -30.0, 30.0)
        dw = wv - AVAIL_W0
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * (dw @ (P @ dw)))

    cur = loss(w)
    for _ in range(iters):
        q = _sigmoid(X @ w)
        g = X.T @ (q - y) + P @ (w - AVAIL_W0)
        Hs = (X * np.maximum(q * (1.0 - q), 1e-6)[:, None]).T @ X + P
        step = np.linalg.solve(Hs, g)
        alpha = 1.0
        while alpha > 1e-4:
            cand = w - alpha * step
            nxt = loss(cand)
            if nxt <= cur:
                w, cur = cand, nxt
                break
            alpha *= 0.5
        if np.abs(alpha * step).max() < 1e-6:
            break
    return w


def calibrate(w, p, h, b2b, star):
    z = avail_features([p], [h], [b2b], [star]) @ np.asarray(w)
    return float(_sigmoid(z[0]))


def availability_rows(M, first_day=None, log=print):
    """Replay past mornings: rewind the model to what was known that day (stats, missed games, injury news
    as published) and record its chance of playing for each of the next 7 days' games, then whether he played.
    Covers rostered players and anyone projected 20+. Returns a DataFrame
    (pid, d, s, h, p, played, b2b, star, healthy = no injury status or note that morning)."""
    api, M.api = M.api, None
    bt = copy.deepcopy(M)
    M.api = api
    bt.cfg["opponent_adjustment"] = "off"
    bt.avail_cal = None
    days = sorted({s_ for gs in bt.games.values() for s_ in gs if s_ < M.cur_sp})
    if not days:
        return pd.DataFrame()
    first_day = first_day or days[0] + 14
    rows = []
    hist = {sp_: r for d_ in getattr(M, "history_daily", {}).values() for sp_, r in d_.items()}
    cur = {t: tm["roster"] for t, tm in M.teams.items()}
    n_days = sum(1 for d in days if d >= first_day)
    for i, d in enumerate([d for d in days if d >= first_day]):
        if i % 10 == 0:
            log(f"  chance of playing: replaying day {i + 1} of {n_days}")
        bt.snapshot(d, hist.get(d, cur), light=True)
        for p in bt.P.values():
            if not (p["rostered"] or p["mean"] >= 20) or p["n"] < 3:
                continue
            L = p["all_logs"]
            for h in range(7):
                s_ = d + h
                if s_ >= M.cur_sp:
                    break
                if s_ not in bt.games.get(p["team"], ()):
                    continue
                if s_ not in L and not (any(x < s_ for x in L) and any(x > s_ for x in L)):
                    continue  # not with this team that day (e.g. traded)
                pp = bt.p_play(p, s_, raw=True)
                healthy = p["inj"] == "ACTIVE" and not bt.get_override(p["name"])
                rows.append((p["id"], d, s_, h, pp, float(s_ in L and L[s_]["min"] > 0),
                             (s_ - 1) in bt.games[p["team"]], p["mean"] >= STAR, healthy))
    return pd.DataFrame(rows, columns=["pid", "d", "s", "h", "p", "played", "b2b", "star", "healthy"])


def availability_check(av, step=7, min_train=3000):
    """Is the chance of playing well calibrated, and does recalibrating it (fitted on earlier weeks only)
    predict who plays better? Brier score = average squared miss (lower is better).
    'helps' = Brier improves by 0.001+ and that holds across players (t >= 2).
    Only players with no injury status or note that morning: in replays an injured player's status comes from
    missed games and news, live it comes from ESPN, so only healthy players' chances carry over."""
    av = av[(av.p > 0) & av.healthy].sort_values("s")
    if len(av) < min_train + 500:
        return None
    s = av.s.values
    start = int(s[min_train])
    parts = []
    for d0 in range(start, int(s[-1]) + 1, step):
        tr, blk = av[av.s < d0], av[(av.s >= d0) & (av.s < d0 + step)]
        if not len(blk):
            continue
        w = fit_logistic(avail_features(tr.p, tr.h, tr.b2b, tr.star), tr.played.values)
        z = avail_features(blk.p, blk.h, blk.b2b, blk.star) @ w
        parts.append(blk.assign(pc=_sigmoid(z)))
    r = pd.concat(parts)
    y = r.played.values
    d = (y - r.p.values) ** 2 - (y - r.pc.values) ** 2
    out = {"n": int(len(r)), "players": int(r.pid.nunique()), "brier_raw": float(((y - r.p) ** 2).mean()),
           "brier_cal": float(((y - r.pc) ** 2).mean()), "t": _cluster_t(d, r.pid.values), "first_day": start}
    out["gain"] = out["brier_raw"] - out["brier_cal"]
    out["helps"] = out["gain"] >= 0.001 and out["t"] >= 2.0
    out["w"] = fit_logistic(avail_features(av.p, av.h, av.b2b, av.star), av.played.values).tolist()
    out["replayed"] = r
    return out


AVAIL_CACHE = os.path.join(HERE, ".availability_check.json")
GAIN_CACHE = os.path.join(HERE, ".gain_calibration.json")
SNAPSHOT_DIR = os.path.join(HERE, ".snapshots")
HIST_LOGS_FMT = os.path.join(HERE, ".history_gamelogs_{season}.json")


def snapshot_path(sp, season, league_id, root=SNAPSHOT_DIR):
    return os.path.join(root, f"l{league_id}_{season}_sp{int(sp):03d}.json")


def load_daily_snapshot(sp, season, league_id, root=SNAPSHOT_DIR):
    """Load an archived daily ESPN snapshot (if recorded for that scoring period)."""
    try:
        with open(snapshot_path(sp, season, league_id, root)) as f:
            data = json.load(f)
        if data.get("league_id") == league_id and data.get("season") == season and data.get("sp") == int(sp):
            return data
    except (OSError, ValueError):
        pass
    return None


def gain_ratio_from(df, planners=("greedy", "combo", "milp"), min_weeks=6):
    """Real gain / predicted gain over team-weeks (pickups that would have failed are left out of the
    prediction: live, today's moves can't fail). Shrunk toward 1 with 6 team-weeks' worth; kept in 0.3-1.0."""
    pr = re_ = 0.0
    n = 0
    for k in planners:
        if f"{k}_pred_kept" not in df:
            continue
        d = df[[f"{k}_pred_kept", f"{k}_gain_real"]].dropna()
        d = d[d[f"{k}_pred_kept"] > 0]
        pr += d[f"{k}_pred_kept"].sum()
        re_ += d[f"{k}_gain_real"].sum()
        n += len(d)
    if n < min_weeks or pr <= 0:
        return None
    raw = re_ / pr
    w = n / (n + 6)
    return {"ratio": float(np.clip(w * raw + (1 - w), 0.3, 1.0)), "raw": float(raw), "team_weeks": int(n)}


def save_gain_cal(gc, cfg, path=GAIN_CACHE):
    if not gc:
        return
    with open(path, "w") as f:
        json.dump(dict(gc, league_id=cfg["league_id"], made=dt.datetime.now().isoformat(timespec="minutes")), f)


def load_gain_cal(path=GAIN_CACHE):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_avail_check(chk, path=AVAIL_CACHE):
    if not chk:
        return
    keep = {k: v for k, v in chk.items() if k != "replayed"}
    keep["made"] = dt.datetime.now().isoformat(timespec="minutes")
    with open(path, "w") as f:
        json.dump(keep, f)


def load_avail_check(path=AVAIL_CACHE):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------- model
class Model:
    def __init__(self, cfg, offline=None, save_raw=None):
        self.cfg = cfg
        self.me = cfg["team_id"]
        raw_repl = cfg.get("replacement_level", "auto")
        self.repl = 30.0 if (raw_repl is None or str(raw_repl).strip().lower() == "auto") else float(raw_repl)
        self.slots = cfg["lineup_slots"]
        self.api = ESPN(cfg, offline, save_raw)
        self.offline = offline
        self.news_overrides = {}

    def update_repl(self):
        """Replacement level: explicit number from Settings, or dynamic average of the streamable
        free-agent tier (truly healthy FAs with 5+ games, ranks 3 through 2 + num_teams)."""
        raw = self.cfg.get("replacement_level", "auto")
        if raw is not None and str(raw).strip().lower() != "auto":
            self.repl = float(raw)
            return self.repl
        fas = sorted(
            (p["mean"] for p in self.P.values()
             if p["fa"] and p.get("espn_inj", p["inj"]) == "ACTIVE" and p["n"] >= 5),
            reverse=True,
        )
        nt = max(4, len(getattr(self, "teams", {})) or 6)
        tier = fas[2:2 + nt] if len(fas) >= 4 else fas
        self.repl = float(np.mean(tier)) if tier else 30.0
        return self.repl

    def get_override(self, name):
        """Injury note for `name`: user's Settings note wins over news-derived notes (ignored in backtests)."""
        if not getattr(self, "backtest_mode", False):
            o = self.cfg.get("overrides", {}).get(name)
            if o is not None:
                return o
        return getattr(self, "news_overrides", {}).get(name)

    def display_status(self, p):
        """Human-readable injury status: shows real ESPN status + return/re-eval date when a news or user
        note is active, instead of the internal 'ACTIVE' placeholder used by p_play()."""
        raw = p.get("espn_inj") or p.get("inj") or "ACTIVE"
        o = self.get_override(p["name"])
        today = self.sp_date(self.cur_sp) if getattr(self, "cur_sp", None) else dt.date.today()
        if o and o.get("kind") == "season_out":
            base = raw if raw != "ACTIVE" else "OUT"
            return f"{base} (season)"
        if o and o.get("back"):
            try:
                bd = dt.date.fromisoformat(o["back"])
                if bd > today:
                    base = raw if raw != "ACTIVE" else "OUT"
                    if o.get("kind") == "reeval" and o.get("reeval_date"):
                        rd = dt.date.fromisoformat(o["reeval_date"])
                        return f"{base} (re-eval {rd.month}/{rd.day}, est {bd.month}/{bd.day})"
                    lbl = "re-eval" if o.get("kind") == "reeval" else "back"
                    return f"{base} ({lbl} {bd.month}/{bd.day})"
            except ValueError:
                pass
        if o and o.get("until"):
            try:
                ud = dt.date.fromisoformat(o["until"])
                if ud >= today and o.get("p") is not None and float(o["p"]) == 0.0:
                    return f"OUT (until {ud.month}/{ud.day})"
            except ValueError:
                pass
        if p.get("short_out"):
            return "OUT (DTD)"
        return raw

    # ---------------- loading
    def load(self, history_weeks=None):
        api = self.api
        self.backtest_mode = False
        self.news_overrides = {}
        self._cache = {}
        self._ros_cache = {}
        L = api.get("league", api.base, params=[("view", v) for v in
                    ["mSettings", "mStatus", "mTeam", "mRoster", "mMatchupScore", "mMatchup"]])
        self.L = L
        self.L_teams = {t["id"]: t for t in L.get("teams", [])}
        self.cur_sp = L["scoringPeriodId"]
        self.cur_week = L["status"]["currentMatchupPeriod"]
        self.final_sp = L["status"].get("finalScoringPeriod", 170)

        sch = api.get("schedule", api.sched_url)
        self.abbr, self.games, dates = {}, {}, {}
        self.opp_team, by_game = {}, {}  # (pro team, day) -> opponent
        for t in sch["settings"]["proTeams"]:
            self.abbr[t["id"]] = t["abbrev"]
            g = t.get("proGamesByScoringPeriod") or {}
            self.games[t["id"]] = set(int(k) for k in g)
            for k, lst in g.items():
                for game in lst:
                    if "date" in game:
                        d = dt.datetime.fromtimestamp(game["date"] / 1000, ET).date()
                        dates.setdefault(int(k), d)
                    h_, a_ = game.get("homeProTeamId"), game.get("awayProTeamId")
                    if h_ and a_:
                        self.opp_team[(t["id"], int(k))] = a_ if h_ == t["id"] else h_
                    elif game.get("id") is not None:  # both teams list the same game id
                        by_game.setdefault((int(k), game["id"]), []).append(t["id"])
        for (k, _), ts in by_game.items():
            if len(ts) == 2:
                self.opp_team.setdefault((ts[0], k), ts[1])
                self.opp_team.setdefault((ts[1], k), ts[0])
        # date of scoring period 1, then one scoring period per day
        sp1 = min(dates)
        self.sp1_date = dates[sp1] - dt.timedelta(days=sp1 - 1)
        self.live = self.fetch_live()

        self.teams = {}
        for t in L["teams"]:
            tc = t.get("transactionCounter") or {}
            self.teams[t["id"]] = {
                "id": t["id"],
                "name": t.get("name") or f"{t.get('location', '')} {t.get('nickname', '')}".strip(),
                "acq": tc.get("matchupAcquisitionTotals") or {},
                "roster": [{"id": e["playerId"], "slot": e["lineupSlotId"]}
                           for e in t["roster"]["entries"]],
            }
            self.teams[t["id"]]["roster_today"] = self.teams[t["id"]]["roster"]
        # Adds and drops made after today's first game start tomorrow (the league's roster lock), so ESPN
        # shows them only on tomorrow's roster. Plan from tomorrow's roster; keep today's for today's games.
        self.pending = {}
        if self.cur_sp < self.final_sp:
            try:
                nxt = api.get("roster_next", api.base, params=[("view", "mRoster"), ("scoringPeriodId", self.cur_sp + 1)])
            except (FileNotFoundError, OSError, ValueError):
                nxt = None
            for t in (nxt or {}).get("teams", []):
                if t["id"] not in self.teams or "roster" not in t:
                    continue
                tomorrow = [{"id": e["playerId"], "slot": e["lineupSlotId"]} for e in t["roster"]["entries"]]
                today_ids = {e["id"] for e in self.teams[t["id"]]["roster_today"]}
                tom_ids = {e["id"] for e in tomorrow}
                if tom_ids != today_ids:
                    self.teams[t["id"]]["roster"] = tomorrow
                    self.pending[t["id"]] = {"adds": sorted(tom_ids - today_ids), "drops": sorted(today_ids - tom_ids)}
        rostered = {e["id"] for t in self.teams.values() for e in t["roster"] + t["roster_today"]}

        fa, waivers = set(), set()
        for key in ("002027", "022027"):
            key = key.replace("2027", str(self.cfg["season"]))
            filt = {"players": {"filterStatus": {"value": ["FREEAGENT", "WAIVERS"]},
                                "limit": self.cfg["free_agent_pool"],
                                "sortAppliedStatTotal": {"sortAsc": False, "sortPriority": 1, "value": key}}}
            r = api.get(f"fa_{key}", api.base, params={"view": "kona_player_info"}, filt=filt)
            for x in r["players"]:
                fa.add(x["player"]["id"])
                if x.get("status") == "WAIVERS":
                    waivers.add(x["player"]["id"])
        # Also pull top free agents by ownership% so injured stashes (missing weeks of totals) aren't hidden.
        try:
            filt_own = {"players": {"filterStatus": {"value": ["FREEAGENT", "WAIVERS"]},
                                    "limit": self.cfg["free_agent_pool"],
                                    "sortPercOwned": {"sortAsc": False, "sortPriority": 1}}}
            r_own = api.get("fa_pctOwned", api.base, params={"view": "kona_player_info"}, filt=filt_own)
            for x in (r_own or {}).get("players", []):
                fa.add(x["player"]["id"])
                if x.get("status") == "WAIVERS":
                    waivers.add(x["player"]["id"])
        except (FileNotFoundError, OSError, ValueError, KeyError):
            pass

        # rosters at the start of past weeks (for the backtest)
        self.history = {}
        if history_weeks == "auto":
            history_weeks = list(range(2, self.cur_week))
        # plus each day's rosters, to replay the moves teams really made
        self.history_daily = {}
        for w in history_weeks or []:
            daily = {}
            for sp in self.week_sps(w):
                if sp >= self.cur_sp:
                    break
                try:
                    h = api.get(f"roster_sp{sp}", api.base, params=[("view", "mRoster"), ("scoringPeriodId", sp)])
                except FileNotFoundError:  # saved test data may only have week starts
                    continue
                daily[sp] = {t["id"]: [{"id": e["playerId"], "slot": e["lineupSlotId"]} for e in t["roster"]["entries"]]
                             for t in h["teams"]}
            if self.week_sps(w)[0] in daily:
                self.history[w] = daily[self.week_sps(w)[0]]
                self.history_daily[w] = daily
        hist_ids = {e["id"] for d in self.history_daily.values() for r in d.values() for es in r.values() for e in es}
        ids = sorted(fa | rostered | hist_ids)
        season, last = str(self.cfg["season"]), str(self.cfg["season"] - 1)
        cards = []
        if self.offline:
            for fpath in sorted(glob.glob(os.path.join(self.offline, "cards_*.json"))):
                with open(fpath) as f:
                    cards.extend(json.load(f)["players"])
        else:
            for i in range(0, len(ids), 50):
                filt = {"players": {"filterIds": {"value": ids[i:i + 50]},
                                    "filterStatsForTopScoringPeriodIds":
                                        {"value": self.cur_sp + 1, "additionalValue": ["00" + season, "00" + last]}}}
                r = api.get(f"cards_{i // 50:02d}", api.base, params={"view": "kona_playercard"}, filt=filt)
                cards.extend(r["players"])

        self.shot_val = shot_values(L.get("settings"))
        self.ages = load_ages(self.offline) if self.cfg.get("age_adjustment", True) else {}
        self.P = {}
        for x in cards:
            p = x["player"]
            logs = {}
            sa = la = None
            for st in p.get("stats") or []:
                if (st.get("statSourceId") == 0 and st.get("statSplitTypeId") == 5
                        and st.get("scoringPeriodId", 0) > 0
                        and st.get("seasonId", self.cfg["season"]) == self.cfg["season"]):
                    logs[st["scoringPeriodId"]] = {"pts": st.get("appliedTotal", 0.0),
                                                   "min": (st.get("stats") or {}).get("40", 0),
                                                   "sh": shot_stats(st.get("stats")),
                                                   "box": box_stats(st.get("stats"))}
                if st.get("id") == "00" + season:
                    sa = st
                if st.get("id") == "00" + last:
                    la = st
            self.P[p["id"]] = {
                "id": p["id"], "name": p["fullName"], "team": p.get("proTeamId"), "pos": p.get("defaultPositionId"),
                "slots": format_slots(p.get("eligibleSlots"), p.get("defaultPositionId")),
                "abbr": self.abbr.get(p.get("proTeamId"), "FA"),
                "inj": p.get("injuryStatus") or "ACTIVE", "espn_raw": p.get("injuryStatus") or "ACTIVE",
                "rostered": p["id"] in rostered, "fa": p["id"] not in rostered,
                "waivers": p["id"] in waivers, "logs": logs, "all_logs": logs,
                "season_avg": sa.get("appliedAverage") if sa else None,
                "season_avg_full": sa.get("appliedAverage") if sa else None,
                "box_season": box_stats(sa.get("stats")) if sa and sa.get("stats") else None,
                "box_last": box_stats(la.get("stats")) if la and la.get("stats") else None,
                "last_avg": la.get("appliedAverage") if la else None,
                "last_gp": (la.get("stats") or {}).get("42", 0) if la else 0,
                "last_sh": (shot_stats(la.get("stats")) if la and sum(shot_stats(la.get("stats"))) > 0 else None),
                "age": self.ages.get(p["id"]),
            }
        owner = {e["id"]: t["id"] for t in self.teams.values() for e in t["roster"]}
        for p in self.P.values():
            p["owner"] = owner.get(p["id"], 0)
        for p in self.P.values():
            self._build(p)
        self.update_repl()
        self._tm_priors = None
        for p in self.P.values():
            self._teammates(p)
        self.check_fresh_outs()
        self.update_repl()
        self.fit_projection_checks()
        self.gain_ratio = 1.0
        if str(self.cfg.get("gain_calibration", "auto")).lower() not in ("off", "false", "no", "0"):
            gc = load_gain_cal()
            if gc and gc.get("league_id") == self.cfg["league_id"] and gc.get("ratio"):
                self.gain_ratio = float(gc["ratio"])
        if not self.offline:
            self.save_daily_snapshot()
        return self

    def save_daily_snapshot(self, root=SNAPSHOT_DIR):
        """Archive today's live ESPN injury statuses, rosters, and projections to `.snapshots/` so future
        backtests have true pre-game injury data instead of reconstructing it from news text.
        Preserves the earliest (`first`) snapshot of each scoring period and refreshes `latest`."""
        if self.offline or getattr(self, "backtest_mode", False):
            return
        try:
            os.makedirs(root, exist_ok=True)
            path = snapshot_path(self.cur_sp, self.cfg["season"], self.cfg["league_id"], root)
            players = {}
            for pid, p in self.P.items():
                if not (p["rostered"] or p.get("espn_raw", "ACTIVE") != "ACTIVE" or p["mean"] >= 15.0):
                    continue
                plays_today = self.cur_sp in self.games.get(p["team"], ())
                players[str(pid)] = {
                    "name": p["name"],
                    "team": p["team"],
                    "espn_raw": p.get("espn_raw", "ACTIVE"),
                    "inj": p["inj"],
                    "short_out": bool(p.get("short_out", False)),
                    "news_override": self.news_overrides.get(p["name"]),
                    "news_info": getattr(self, "news_info", {}).get(pid, ""),
                    "owner": p["owner"],
                    "waivers": bool(p.get("waivers", False)),
                    "mean": round(float(p["mean"]), 2),
                    "sd": round(float(p["sd"]), 2),
                    "mean_se": round(float(p.get("mean_se", 0.0)), 2),
                    "p_today": round(float(self.p_play(p, self.cur_sp)), 3) if plays_today else None,
                    "day_mean": round(float(self.day_mean(p, self.cur_sp)), 2) if plays_today else None,
                    "out_streak": int(p.get("out_streak", 0)),
                }
            rosters = {str(tid): tm.get("roster_today", tm["roster"]) for tid, tm in self.teams.items()}
            snap = {"ts": dt.datetime.now(ET).isoformat(timespec="minutes"), "rosters": rosters, "players": players}
            existing = load_daily_snapshot(self.cur_sp, self.cfg["season"], self.cfg["league_id"], root)
            doc = {
                "league_id": self.cfg["league_id"],
                "season": self.cfg["season"],
                "sp": int(self.cur_sp),
                "date": self.sp_date(self.cur_sp).isoformat(),
                "week": int(self.cur_week),
                "first": existing["first"] if existing and "first" in existing else snap,
                "latest": snap,
            }
            fd, tmp = tempfile.mkstemp(dir=root, prefix=".snap_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(doc, f, separators=(",", ":"))
                os.replace(tmp, path)
            except OSError:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        except OSError:
            pass

    def refresh_live(self):
        """Fast update between full reloads: matchup scores, today's rosters and lineups, tomorrow's roster
        (moves made after today's first game), the NBA scoreboard, and today's box scores for players on
        the two teams in this matchup. Returns a list of reasons the plan should be rebuilt (new day, roster
        or injury-status changes); empty if this quick update was enough."""
        api, why = self.api, []
        L = api.get("league" if self.offline else "league_live", api.base,
                    params=[("view", v) for v in ["mStatus", "mTeam", "mRoster", "mMatchupScore"]])
        if L["scoringPeriodId"] != self.cur_sp:
            return ["a new day"]
        self.L["schedule"] = L.get("schedule", self.L["schedule"])
        for t in L["teams"]:
            if t["id"] not in self.teams or "roster" not in t:
                continue
            today = [{"id": e["playerId"], "slot": e["lineupSlotId"]} for e in t["roster"]["entries"]]
            if {e["id"] for e in today} != {e["id"] for e in self.teams[t["id"]]["roster_today"]}:
                why.append(f"a roster move by {self.teams[t['id']]['name']}")
            self.teams[t["id"]]["roster_today"] = today  # lineup slots can change during the day
            if t["id"] not in self.pending:
                self.teams[t["id"]]["roster"] = today
            for e in t["roster"]["entries"]:
                pl = ((e.get("playerPoolEntry") or {}).get("player") or {})
                st = pl.get("injuryStatus")
                p = self.P.get(e["playerId"])
                if st and p and st != p.get("espn_raw"):
                    why.append(f"{p['name']} is now {st.lower().replace('_', ' ')}")
                    p["espn_raw"] = st
        if not self.offline and self.cur_sp < self.final_sp:
            try:
                nxt = api.get("roster_next", api.base, params=[("view", "mRoster"), ("scoringPeriodId", self.cur_sp + 1)])
                for t in nxt.get("teams", []):
                    if t["id"] in self.teams and "roster" in t:
                        tom = {e["playerId"] for e in t["roster"]["entries"]}
                        if tom != {e["id"] for e in self.teams[t["id"]]["roster"]}:
                            why.append(f"a move by {self.teams[t['id']]['name']} that starts tomorrow")
            except Exception:  # noqa: BLE001
                pass
        self.live = self.fetch_live()
        opp = self.opp_of(self.cur_week)
        ids = [e["id"] for tid in (self.me, opp) if tid in self.teams for e in self.teams[tid]["roster_today"]
               if e["id"] in self.P and self.cur_sp in self.games.get(self.P[e["id"]]["team"], ())]
        if ids and not self.offline:
            for i in range(0, len(ids), 50):
                filt = {"players": {"filterIds": {"value": ids[i:i + 50]},
                                    "filterStatsForTopScoringPeriodIds": {"value": 2, "additionalValue": []}}}
                try:
                    r = api.get("cards_live", api.base, params={"view": "kona_playercard"}, filt=filt)
                except Exception:  # noqa: BLE001
                    break
                for x in r.get("players", []):
                    p = self.P.get(x["player"]["id"])
                    for st in x["player"].get("stats") or []:
                        if (p and st.get("statSourceId") == 0 and st.get("statSplitTypeId") == 5
                                and st.get("scoringPeriodId") == self.cur_sp):
                            st_map = st.get("stats") or {}
                            p["all_logs"][self.cur_sp] = p["logs"][self.cur_sp] = {
                                "pts": st.get("appliedTotal", 0.0), "min": st_map.get("40", 0),
                                "sh": shot_stats(st_map), "box": box_stats(st_map)}
        self._cache = {}
        self._ros_cache = {}
        return why

    def check_fresh_outs(self, log=print):
        """Reads recent injury news for injured players who matter (yours, rostered elsewhere, or projected 28+).
        A return date in the news ('targeting Thursday', 're-evaluated in 7-10 days') becomes an injury note:
        out until that day, then that day's chance (e.g. 70% for 'targeting'), then normal. A player just ruled
        out (one game missed at most) with no timeline is treated as day to day. Your own notes in Settings
        always win. Without news (offline, network refused), ESPN's status stands."""
        for p_ in self.P.values():
            if "espn_inj" in p_:
                p_["inj"] = p_.pop("espn_inj")
            p_.pop("short_out", None)
        self.fresh_outs, self.news_info, self.news_overrides = {}, {}, {}
        if getattr(self, "backtest_mode", False):
            return
        mine = {e["id"] for e in self.teams[self.me]["roster"]}
        cands = [p for p in self.P.values() if p["inj"] in ("OUT", "INJURY_RESERVE")
                 and (p["id"] in mine or p["rostered"] or p["mean"] >= 28 or p.get("avg_min", 0.0) >= 22.0)]
        if not cands:
            return
        url = "https://site.api.espn.com/apis/fantasy/v2/games/fba/news/players"

        def one(p):
            try:
                if self.offline:
                    data = self.api.get(f"news_{p['id']}", url, params={"playerId": p["id"], "limit": 20})
                else:
                    import requests  # public endpoint: avoid sharing non-thread-safe requests.Session across threads
                    r_ = requests.get(url, params={"playerId": p["id"], "limit": 20}, timeout=8)
                    r_.raise_for_status()
                    data = r_.json()
                    if self.api.save_dir:
                        os.makedirs(self.api.save_dir, exist_ok=True)
                        with open(os.path.join(self.api.save_dir, f"news_{p['id']}.json"), "w") as fh:
                            json.dump(data, fh)
                return p, news_items(data)
            except SystemExit:
                raise
            except Exception:  # noqa: BLE001  (no news file offline, network refused...)
                return p, None
        if self.offline:
            res = [one(p) for p in cands]
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(8) as ex:
                res = list(ex.map(one, cands))
        now = (dt.datetime.combine(self.sp_date(self.cur_sp), dt.time(23, 59), tzinfo=ET)
               if self.offline and getattr(self, "cur_sp", None) and getattr(self, "sp1_date", None)
               else dt.datetime.now(ET))
        today = now.date()
        for p, items in res:
            if items is None:
                continue
            latest = next(((w_, h) for w_, h, st in items if _INJ_SENT.search(h + " " + st[:200]) or _H_OUT.search(h)
                           or _H_DTD.search(h) or _H_BACK.search(h)), None)
            if latest:
                self.news_info[p["id"]] = f"{latest[0].month}/{latest[0].day}: {latest[1]}"
            if p["name"] in self.cfg.get("overrides", {}):
                continue  # your note wins
            r = news_return(items, now)
            if r and r.get("kind") == "long_out":
                self.fresh_outs[p["id"]] = r["how"]
                continue  # leave ESPN OUT status intact; never downgrade to short_out (DTD)
            if r and r["back"]:
                back = max(r["back"], today)
                kind = r.get("kind", "target")
                p["espn_inj"] = p["inj"]
                p["inj"] = "ACTIVE"  # out until the return/re-eval day, then ramps or plays at r["p"]
                if kind == "season_out":
                    ov = {"back": back.isoformat(), "p": 0.0, "kind": "season_out",
                          "until": back.isoformat(), "from_news": True}
                    desc = r["how"]
                elif kind == "reeval":
                    rd = r.get("reeval_date")
                    ov = {"back": back.isoformat(), "p": r["p"], "k_post": r.get("k_post", 3.5), "kind": "reeval",
                          "until": (back + dt.timedelta(days=21)).isoformat(), "from_news": True}
                    if rd:
                        ov["reeval_date"] = rd.isoformat()
                    if r.get("inj_type"):
                        ov["inj_type"] = r["inj_type"]
                    desc = f"est return {back.month}/{back.day} ({r['how']}; {r['p']:.0%} then gradual ramp)"
                elif kind == "timeline":
                    ov = {"back": back.isoformat(), "p": r["p"], "k_post": r.get("k_post", 2.5), "kind": "timeline",
                          "until": (back + dt.timedelta(days=14)).isoformat(), "from_news": True}
                    desc = f"est return {back.month}/{back.day} ({r['how']}; {r['p']:.0%} then gradual ramp)"
                elif kind == "near_return":
                    ov = {"back": back.isoformat(), "p": r["p"], "k_post": r.get("k_post", 2.0), "kind": "near_return",
                          "until": (back + dt.timedelta(days=14)).isoformat(), "from_news": True}
                    desc = f"est return {back.month}/{back.day} ({r['how']}; {r['p']:.0%} then gradual ramp)"
                else:
                    ov = {"back": back.isoformat(), "p": r["p"], "kind": "target",
                          "until": (back + dt.timedelta(days=2)).isoformat(), "from_news": True}
                    desc = f"due back {back.month}/{back.day} ({r['how']}; {r['p']:.0%} for that game, from news)"
                self.news_overrides[p["name"]] = ov
                self.fresh_outs[p["id"]] = desc
            elif p.get("out_streak", 0) <= 1 and p["inj"] == "OUT":
                p["short_out"] = True
                self.fresh_outs[p["id"]] = "short absence: no timeline in the news, treated as day to day"
        self._cache = {}
        self._ros_cache = {}

    # ---------------- live games (today)
    def fetch_live(self):
        """Today's NBA games from ESPN's public scoreboard, by pro team id:
        state (pre / in / post), share of regulation left, and the clock text. Empty if unavailable."""
        out = {}
        try:
            path = os.path.join(self.offline, "scoreboard.json") if self.offline else None
            if self.offline:
                if not os.path.exists(path):
                    return out
                with open(path) as f:
                    data = json.load(f)
            else:
                import requests  # no league cookies on this request: it's a public page
                day = self.sp_date(self.cur_sp).strftime("%Y%m%d")
                r = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
                                 params={"dates": day}, timeout=15)
                r.raise_for_status()
                data = r.json()
                if self.api.save_dir:
                    os.makedirs(self.api.save_dir, exist_ok=True)
                    with open(os.path.join(self.api.save_dir, "scoreboard.json"), "w") as f:
                        json.dump(data, f)
        except Exception:
            return out
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            st = comp.get("status") or ev.get("status") or {}
            typ = st.get("type") or {}
            state = typ.get("state", "pre")
            period, clock = int(st.get("period") or 0), float(st.get("clock") or 0)
            if state == "in":
                left = (4 - period) * 720 + clock if period <= 4 else clock
                frac = min(1.0, max(0.0, left / 2880))
            else:
                frac = 1.0 if state == "pre" else 0.0
            for c in comp.get("competitors", []):
                try:
                    out[int(c["team"]["id"])] = {"state": state, "frac_left": frac,
                                                 "detail": typ.get("shortDetail", "")}
                except (KeyError, ValueError, TypeError):
                    pass
        return out

    def live_state(self, team):
        """Live state of a pro team's game today, or None when unknown (no scoreboard, or backtest)."""
        if getattr(self, "backtest_mode", False) or not getattr(self, "live", None):
            return None
        return self.live.get(team)

    def live_remaining(self, tid):
        """Starters whose game is in progress right now, with the points still to come:
        his usual game scaled by the share of the game left (spread shrinks with it too)."""
        out = []
        if getattr(self, "backtest_mode", False) or not getattr(self, "live", None):
            return out
        for e in self.teams[tid].get("roster_today", self.teams[tid]["roster"]):
            if e["slot"] >= 12:  # bench or IR: his points don't count
                continue
            p = self.P.get(e["id"])
            if not p or self.cur_sp not in self.games.get(p["team"], ()):
                continue
            st = self.live.get(p["team"])
            if not st or st["state"] != "in" or st["frac_left"] <= 0:
                continue
            lg = p["logs"].get(self.cur_sp, {"min": 0, "pts": 0.0})
            f = st["frac_left"]
            if lg["min"] > 0:
                play = 1.0
            else:  # hasn't checked in yet: less likely to the later it gets
                play = self.p_play(p, self.cur_sp) * (0.9 if f > 0.75 else 0.3 if f > 0.4 else 0.05)
            out.append({"id": p["id"], "p": play, "m": self.day_mean(p, self.cur_sp) * f,
                        "sd": p["sd"] * float(np.sqrt(f)), "so_far": lg["pts"], "min": lg["min"],
                        "frac": f, "detail": st["detail"]})
        return out

    # ---------------- dates and weeks
    def sp_date(self, sp):
        return self.sp1_date + dt.timedelta(days=sp - 1)

    def label(self, sp):
        d = self.sp_date(sp)
        return f"{d.strftime('%a')} {d.month}/{d.day}"

    def date_to_sp(self, s):
        s = str(s)
        if "-" in s:
            d = dt.date.fromisoformat(s)
        else:
            mo, da = (int(v) for v in s.split("/")[:2])
            year = self.cfg["season"] - 1 if mo >= 9 else self.cfg["season"]
            d = dt.date(year, mo, da)
        return (d - self.sp1_date).days + 1

    def week_table(self):
        """Days (scoring periods) in each fantasy week. Weeks run Monday to Sunday, except that ESPN merges
        the two calendar weeks around the All-Star break into one long week. ESPN doesn't list week dates,
        so the number of weeks comes from the league settings (or the season's last day), and the extra
        calendar week is merged where the two neighbouring weeks have the fewest game days."""
        if getattr(self, "_weeks", None):
            return self._weeks
        first_len = 7 - self.sp1_date.weekday()  # through the first Sunday
        cal = [list(range(1, first_len + 1))]
        sp = first_len + 1
        while sp <= self.final_sp:
            cal.append(list(range(sp, min(sp + 7, self.final_sp + 1))))
            sp += 7
        n = 0
        try:
            mp = self.L["settings"]["scheduleSettings"]["matchupPeriods"]
            n = max(int(x) for v in mp.values() for x in v)
        except (KeyError, TypeError, ValueError):
            pass
        game_days = lambda wk: sum(1 for x in wk if any(x in g for g in self.games.values()))
        while n and len(cal) > n:
            i = min(range(len(cal) - 1), key=lambda j: (game_days(cal[j]) + game_days(cal[j + 1]), -j))
            cal[i:i + 2] = [cal[i] + cal[i + 1]]
        self._weeks = cal
        return cal

    def playoff_rounds(self):
        """List of (round_num, set_of_sps) for each playoff matchup period after the regular season."""
        try:
            ss = self.L["settings"]["scheduleSettings"]
            reg = int(ss["matchupPeriodCount"])
            mids = sorted(int(k) for k in ss["matchupPeriods"] if int(k) > reg)
        except (KeyError, TypeError, ValueError):
            return []
        return [(i + 1, {sp for wk in ss["matchupPeriods"][str(m)] for sp in self.week_sps(int(wk))})
                for i, m in enumerate(mids)]

    def playoff_sps(self):
        """Days of the fantasy playoffs (weeks after the regular season, from the league settings)."""
        return {sp for _, sps in self.playoff_rounds() for sp in sps}

    def week_sps(self, w):
        weeks = self.week_table()
        if 1 <= w <= len(weeks):
            return list(weeks[w - 1])
        last = weeks[-1][-1] if weeks else 0  # past the season: keep counting 7-day weeks
        start = last + 1 + (w - len(weeks) - 1) * 7
        return list(range(start, start + 7))

    def rem_sps(self, w, from_sp=None):
        return [s for s in self.week_sps(w) if s >= (from_sp or self.cur_sp)]

    def move_limit(self, w):
        """Adds allowed this week: reads ESPN's acquisitionSettings when 'auto' (default),
        or honors an explicit int, None (no limit), or 'game_days'."""
        lim = self.cfg.get("weekly_move_limit", "auto")
        if lim in (None, "", "none"):
            return None
        if lim == "auto":
            acq = ((getattr(self, "L", None) or {}).get("settings") or {}).get("acquisitionSettings") or {}
            raw = acq.get("matchupAcquisitionLimit")
            if raw is not None:
                raw_f = float(raw)
                if raw_f < 0:
                    return None
                if acq.get("matchupLimitPerScoringPeriod"):
                    gd = sum(1 for s in self.week_sps(w) if any(s in g for g in self.games.values()))
                    return int(round(raw_f * gd))
                return int(round(raw_f))
            return 7
        if lim == "game_days":  # one per day with games
            return sum(1 for s in self.week_sps(w) if any(s in g for g in self.games.values()))
        return int(lim)

    # ---------------- player model
    def _is_live_sp(self, p, sp):
        return sp == self.cur_sp and (getattr(self, "live", None) or {}).get(p["team"], {}).get("state") == "in"

    def _build(self, p):
        cfg = self.cfg
        live_now = self._is_live_sp(p, self.cur_sp)
        played = sorted(s for s, l in p["logs"].items() if l["min"] > 0 and not self._is_live_sp(p, s))
        n, H = len(played), cfg["recency_half_life_games"]
        w = np.array([0.5 ** ((n - 1 - i) / H) for i in range(n)]) if n else np.array([])
        pts_raw = np.array([p["logs"][s]["pts"] for s in played], dtype=float) if n else np.array([])
        if live_now:
            p.setdefault("espn_season_avg", p["season_avg"])
            p["season_avg"] = float(pts_raw.mean()) if n else p["espn_season_avg"]
        elif "espn_season_avg" in p:
            p["season_avg"] = p["espn_season_avg"]
        S = np.array([p["logs"][s].get("sh", (0,) * 6) for s in played], dtype=float) if n else np.zeros((0, 6))
        pts, la_adj = adjusted_inputs(self, p, S, pts_raw)
        p["shot_adj"] = float((w * (pts - pts_raw)).sum() / w.sum()) if n else 0.0  # recency-weighted, per game
        p["shot_adj_season"] = float((pts - pts_raw).mean()) if n else 0.0
        W = float(w.sum()) if n else 0.0
        m_raw = float((w * pts_raw).sum() / W) if n else 0.0
        v = float((w * (pts_raw - m_raw) ** 2).sum() / W) if n else 0.0
        k = cfg["prior_weight_games"]
        has_last = la_adj is not None and p["last_gp"] >= 10
        k0 = getattr(self, "shrink_k", 0)
        cur_tg = self.games.get(p["team"], ())
        non_team = [s for s in played if s not in cur_tg]
        team_since = (max(non_team) + 1) if non_team else 0
        p["team_since"] = team_since
        if team_since > 0:
            old_played = [s for s in played if s < team_since]
            best_tid, best_hit = None, 0
            for tid_, gs_ in self.games.items():
                if tid_ == p["team"]:
                    continue
                hit = sum(1 for s in old_played if s in gs_)
                if hit > best_hit:
                    best_tid, best_hit = tid_, hit
            old_tg = (self.games.get(best_tid, ())
                      if best_tid is not None and best_hit >= max(2, len(old_played) // 2) else ())
            sched_p = {s for s in old_tg if s < team_since} | {s for s in cur_tg if s >= team_since}
        else:
            sched_p = cur_tg
        mins_arr = np.array([p["logs"][s]["min"] for s in played], dtype=float) if n else np.array([])
        ex_mask = injury_exit_mask(played, mins_arr, sched_p, self.cur_sp) if n >= 4 else np.zeros(n, dtype=bool)
        keep_m = ~ex_mask
        use_clean = bool(ex_mask.any()) and int(keep_m.sum()) >= 3
        pts_fit = pts[keep_m] if use_clean else pts
        mins_fit = mins_arr[keep_m] if use_clean else mins_arr
        played_fit = [played[i] for i in range(n) if keep_m[i]] if use_clean else played
        p["injury_exits"] = [played[i] for i in range(n) if ex_mask[i]] if use_clean else []
        mean, mu_season, k_pr, _, weff = bayes_projection(
            pts_fit, H, k, la_adj if has_last else None, p["last_gp"] if has_last else 0,
            k_new=k0, repl=self.repl, mins=mins_fit if len(pts_fit) >= 3 else None
        )
        if n == 0 and not has_last and p["season_avg"] is not None:
            mean = mu_season = float(p["season_avg"])
        p["mean"] = mean
        ch = getattr(self, "proj_choice", "points")
        if ch != "points" and len(pts_fit) >= 3:  # minutes-based projection, when it tested better
            prior_m = la_adj if has_last else mu_season
            k_m = k_pr if has_last else k
            mp = minutes_projection(pts_fit, mins_fit, k_m, prior_m, ch[0])
            p["mean"] = ch[1] * mp + (1 - ch[1]) * p["mean"]
        # Long-term ROS/trade baseline: excludes unrecovered injury exits & 1st-game-back ramp games
        ros_mask = ros_outlier_mask(played, mins_arr, sched_p, self.cur_sp) if n >= 4 else ex_mask
        keep_ros = ~ros_mask
        if bool(ros_mask.any()) and not np.array_equal(ros_mask, ex_mask) and int(keep_ros.sum()) >= 3:
            pts_r, mins_r = pts[keep_ros], mins_arr[keep_ros]
            m_ros, mu_r, k_pr_r, _, _ = bayes_projection(
                pts_r, H, k, la_adj if has_last else None, p["last_gp"] if has_last else 0,
                k_new=k0, repl=self.repl, mins=mins_r if len(pts_r) >= 3 else None
            )
            if ch != "points" and len(pts_r) >= 3:
                mp_r = minutes_projection(pts_r, mins_r, k_pr_r if has_last else k, la_adj if has_last else mu_r, ch[0])
                m_ros = ch[1] * mp_r + (1 - ch[1]) * m_ros
            p["mean_ros"] = m_ros
            p["ros_exits"] = [played[i] for i in range(n) if ros_mask[i]]
        else:
            p["mean_ros"] = p["mean"]
            p["ros_exits"] = list(p["injury_exits"])
        psd = 0.3 * p["mean"] + 4
        p["sd"] = float(np.sqrt((weff * v * (n / (n - 1) if n > 1 else 1) + 6 * psd ** 2) / (weff + 6)))
        n_info = len(pts_fit) + (k_pr if has_last else max(float(k0), 3.0))
        p["mean_se"] = float(p["sd"] / np.sqrt(max(1.0, n_info)))
        p["pred_sd"] = float(np.sqrt(p["sd"] ** 2 + p["mean_se"] ** 2))
        p["n"], p["recent"], p["prior"], p["played"] = n, m_raw, (la_adj if has_last else mu_season), played
        p["last_adj"] = la_adj
        p["adj_pts"] = {played[i]: float(pts[i]) for i in range(n)}
        tg = sum(1 for s in sched_p if n and played[0] <= s < self.cur_sp)
        miss = max(0, tg - sum(1 for s in played if s < self.cur_sp))
        p["miss_rate"] = (miss + 1) / (tg + 12)
        # team games missed in a row right before today (0 if he played the last one)
        streak = 0
        for s_ in sorted((g for g in sched_p if g < self.cur_sp), reverse=True):
            if s_ in p["logs"] and p["logs"][s_]["min"] > 0:
                break
            streak += 1
        p["out_streak"] = streak
        p["last10"] = [round(p["logs"][s]["pts"], 1) for s in played[-10:]]
        p["wmap"] = {s: float(w[i]) for i, s in enumerate(played)}
        n_fit = len(played_fit)
        if n_fit >= 3:
            wm = _wts(n_fit, MIN_HALF_LIFE)
            Wm = float(wm.sum())
            weff_m = float(Wm * Wm / (wm @ wm))
            alpha_m = MIN_MARGINAL_EFF * (weff_m / (weff_m + MIN_RECENCY_SHRINK))
            w_eff_m = (1.0 - alpha_m) * (1.0 / n_fit) + alpha_m * (wm / Wm)
            p["wmap_m"] = {played_fit[i]: float(w_eff_m[i]) for i in range(n_fit)}
            for s_ex in p["injury_exits"]:
                p["wmap_m"][s_ex] = 0.0
        else:
            p["wmap_m"] = p["wmap"]
        p["avg_min"] = float(np.mean(mins_fit)) if n_fit else 0.0
        p["ppm"] = float(sum(pts_fit) / max(1.0, sum(mins_fit))) if n_fit else 0.0

    def _precompute_tm_priors(self):
        """Positional minutes-redistribution prior: when a rotation teammate sits (avg_min >= 18),
        estimate each healthy teammate's expected minutes gain using positional proximity and headroom."""
        by_team = {}
        for p in self.P.values():
            if p["n"] >= 3 and p["avg_min"] >= 8.0:
                by_team.setdefault(p["team"], []).append(p)
        priors = {}
        for plist in by_team.values():
            for q in plist:
                if q["avg_min"] < 18.0:
                    continue
                weights = {}
                for p in plist:
                    if p["id"] == q["id"]:
                        continue
                    headroom = max(0.0, 38.0 - p["avg_min"])
                    rot_w = float(np.sqrt(max(4.0, p["avg_min"])))
                    w_pq = _pos_sim(p.get("pos"), q.get("pos")) * headroom * rot_w
                    if w_pq > 0:
                        weights[p["id"]] = w_pq
                w_tot = sum(weights.values())
                sink = max(0.0, 350.0 - 0.5 * w_tot)
                denom = w_tot + sink
                if denom > 0:
                    for pid, w_pq in weights.items():
                        hp = self.P[pid]
                        dm = min(q["avg_min"] * (w_pq / denom), max(0.0, 38.0 - hp["avg_min"]), 12.0)
                        priors[(pid, q["id"])] = TM_PRIOR_ALPHA * dm
        self._tm_priors = priors

    def _teammates(self, p):
        """Role changes when rotation teammates sit, fitted jointly via prior-centered ridge regression
        on luck-adjusted game logs so co-missing teammates split credit and Day-1 injuries work smoothly."""
        if getattr(self, "_tm_priors", None) is None:
            self._precompute_tm_priors()
        p["tm"] = []
        if p["n"] < 6:
            return
        p_since = p.get("team_since", 0)
        played = [s for s in p["played"] if s >= p_since]
        if len(played) < 3:
            return
        logs = p["logs"]
        wmap = p.get("wmap_m") or p["wmap"]
        adj_pts = p.get("adj_pts") or {s: logs[s]["pts"] for s in played}
        wsum = sum(wmap.values())
        tqs = []
        for q in self.P.values():
            if q["team"] != p["team"] or q["id"] == p["id"] or q["n"] < 3 or q["avg_min"] < 18.0:
                continue
            shared_since = max(p_since, q.get("team_since", 0))
            qs = {s for s in q["played"] if s >= shared_since}
            on_team = q["logs"]  # a log entry (even 0 minutes) means he was on the roster that day
            W = [s for s in played if s >= shared_since and s in qs]
            WO = [s for s in played if s >= shared_since and s not in qs and s in on_team]
            if len(W) < 2 and len(WO) < 3:
                continue
            pr_dm = self._tm_priors.get((p["id"], q["id"]), 0.0)
            if len(WO) < 3 and pr_dm < 0.4:
                continue
            tqs.append((q, W, WO, pr_dm))
        if not tqs:
            return
        n_g, m_q = len(played), len(tqs)
        X = np.zeros((n_g, m_q + 1))
        X[:, 0] = 1.0
        b_prior = np.zeros(m_q + 1)
        for j, (_, _, WO, pr_dm) in enumerate(tqs):
            b_prior[j + 1] = pr_dm
            wo_set = set(WO)
            for i, s in enumerate(played):
                if s in wo_set:
                    X[i, j + 1] = 1.0
        y_min = np.array([logs[s]["min"] for s in played], dtype=float)
        # Adaptive minutes shrinkage: keep L_min=8.0 generally (best on healthy rosters), but relax to 3.0
        # when a star (>=35 ppg) has missed >=4 games and the backup's minutes jump is consistently large
        # (raw jump >=5.0 min, SD <=5.0 min). Validated on 3,168 causal games (improves All, Star-OUT & Bench-SO).
        l_mins = [0.0]
        for q, W, WO, _ in tqs:
            lm_j = 8.0
            if q["mean"] >= 35.0 and len(WO) >= 4 and len(W) >= 2:
                wo_m = [float(logs[s]["min"]) for s in WO]
                w_m = [float(logs[s]["min"]) for s in W]
                if float(np.std(wo_m, ddof=1)) <= 5.0 and (float(np.mean(wo_m)) - float(np.mean(w_m))) >= 5.0:
                    lm_j = 3.0
            l_mins.append(lm_j)
        L_diag = np.array(l_mins)
        Am = X.T @ X + np.diag(L_diag)
        rhs = X.T @ y_min + L_diag * b_prior
        try:
            beta_m = np.linalg.solve(Am, rhs)
        except np.linalg.LinAlgError:
            beta_m = np.linalg.lstsq(Am, rhs, rcond=None)[0]
        base_min = float(beta_m[0])
        # usage (luck-adjusted points per minute) shifts are only trusted when a star sits with >=3 games without
        star_idx = [j for j, (q, W, WO, _) in enumerate(tqs) if q["mean"] >= 35 and len(WO) >= 3 and len(W) >= 3]
        beta_u = {}
        if star_idx:
            Xs = np.column_stack([np.ones(n_g)] + [X[:, j + 1] for j in star_idx])
            y_ppm = np.array([adj_pts[s] / max(1.0, logs[s]["min"]) for s in played], dtype=float)
            wm = np.maximum(1.0, y_min) / max(1.0, p["avg_min"])
            Xw = Xs * wm[:, None]
            Au = Xw.T @ Xs + np.diag([0.0] + [20.0] * len(star_idx))
            try:
                bu = np.linalg.solve(Au, Xw.T @ y_ppm)
            except np.linalg.LinAlgError:
                bu = np.linalg.lstsq(Au, Xw.T @ y_ppm, rcond=None)[0]
            for idx_k, j in enumerate(star_idx):
                beta_u[j] = float(bu[idx_k + 1])
        for j, (q, W, WO, _) in enumerate(tqs):
            dmin = float(np.clip(beta_m[j + 1], -12.0, 12.0))
            dppm = beta_u.get(j, 0.0)
            eff = dmin * p["ppm"] + dppm * max(1.0, base_min + dmin)
            eff = float(np.clip(eff, -0.3 * p["mean"], 0.65 * p["mean"]))
            if abs(eff) < 0.75:
                continue
            p["tm"].append({"q": q["id"], "name": q["name"], "delta": eff, "dmin": dmin,
                            "n_without": len(WO), "n_with": len(W),
                            "frac_wo": sum(wmap[s] for s in WO) / wsum})

    def p_play(self, p, sp, raw=False):
        """Chance he plays on day sp: the rules below, then, for players with no injury status or note and when it
        tested better, recalibrated with how often such players really played (back-to-backs, rest, days ahead)."""
        v = self._p_play_raw(p, sp)
        w = getattr(self, "avail_cal", None)
        if raw or not w or v <= 0.0 or p["inj"] != "ACTIVE" or p.get("short_out"):
            return v
        o = self.get_override(p["name"])
        if o and not (o.get("until") and sp > self.date_to_sp(o["until"])):
            return v  # an injury note (yours or from the news) decides
        return calibrate(w, v, sp - self.cur_sp, (sp - 1) in self.games.get(p["team"], ()), p["mean"] >= STAR)

    def _p_play_raw(self, p, sp):
        base = 1 - min(0.25, 0.6 * p["miss_rate"])
        o = self.get_override(p["name"])
        if o and not (o.get("until") and sp > self.date_to_sp(o["until"])):
            back_sp = self.date_to_sp(o["back"]) if o.get("back") else None
            if back_sp is not None and sp < back_sp:
                return 0.0
            if o.get("p") is not None:
                p0 = float(o["p"])
                k_post = float(o.get("k_post", 0) or 0)
                if k_post > 0 and back_sp is not None:
                    g_since = sum(1 for g in self.games.get(p["team"], ()) if back_sp <= g <= sp)
                    if g_since <= 1:
                        return min(base, p0)
                    return min(base, p0 + (base - p0) * (g_since - 1) / (g_since - 1 + k_post))
                return p0
        d = sp - self.cur_sp
        s = p["inj"]
        if s == "OUT" and p.get("short_out"):
            # just ruled out, no timeline in the news: misses his next game, then probably back soon
            if sp == self.cur_sp:
                return 0.0
            k = sum(1 for g in self.games.get(p["team"], ()) if self.cur_sp <= g <= sp)
            if k <= 1:
                return 0.0
            return min(base, 0.55 if k == 2 else (0.75 if k == 3 else base))
        if s in ("OUT", "INJURY_RESERVE"):
            # The longer he has already been out, the longer he is likely to stay out:
            # chance he is back by his j-th team game from today = (j - 1) / (j - 1 + games already missed).
            j = sum(1 for g in self.games.get(p["team"], ()) if self.cur_sp <= g <= sp)
            if j <= 1:
                return 0.0
            k = max(2 if s == "OUT" else 8, p.get("out_streak", 0))
            return min(base, (j - 1) / (j - 1 + k))
        if s == "SUSPENSION":
            return 0.0 if d <= 1 else base
        if s == "DOUBTFUL":
            return 0.2 if d <= 1 else 0.6 * base
        if s in ("DAY_TO_DAY", "QUESTIONABLE"):
            return 0.6 if d <= 1 else (0.8 if d <= 3 else base)
        return base

    def day_mean(self, p, sp, ros=False):
        m = p.get("mean_ros", p["mean"]) if ros else p["mean"]
        o = self.get_override(p["name"])
        if o and o.get("mult"):
            m *= o["mult"]
        adj = 0.0
        for t in p["tm"]:
            q = self.P[t["q"]]
            pq = self.p_play(q, sp, raw=ros)
            if t["n_without"] < 3 and pq > TM_PRIOR_MIN_P:
                continue
            adj += t["delta"] * ((1 - pq) - t["frac_wo"])
        adj = float(np.clip(adj, -0.35 * m, 0.70 * m))
        if ros:
            return max(0.0, (m + adj) * self.return_factor(p, sp))
        return max(0.0, (m + adj) * self.opp_factor(p, sp) * self.b2b_factor(p, sp) * self.return_factor(p, sp))

    def ramp_candidate(self, p):
        """Is he coming back from a real absence (4+ straight games missed, out, on IR, or a return date)?"""
        if p.get("short_out"):
            return False
        o = self.get_override(p["name"])
        if o and o.get("back") and self.date_to_sp(o["back"]) > self.cur_sp:
            return True
        return p.get("out_streak", 0) >= 1 or p["inj"] in ("OUT", "INJURY_RESERVE")

    def return_factor(self, p, sp):
        """Players usually play fewer minutes in their first games back after missing 4+ straight games. Given he
        plays on day sp, the chance it's his 1st or 2nd game back (from the chance he's back by each team game)
        after such an absence, times the cut."""
        ramp = self.cfg.get("return_ramp") or []
        if not ramp or not self.ramp_candidate(p):
            return 1.0
        tg = sorted(g for g in self.games.get(p["team"], ()) if self.cur_sp <= g <= sp)
        if not tg or tg[-1] != sp:
            return 1.0
        c = [self._p_play_raw(p, g) for g in tg[-3:]]
        c = [0.0] * (3 - len(c)) + c
        cj = c[-1]
        if cj <= 0:
            return 1.0
        i, miss = len(tg), p.get("out_streak", 0)  # if he returns at team game i he'll have missed miss + i - 1
        f1 = max(0.0, cj - c[1]) / cj if miss + i - 1 >= RAMP_MIN_OUT else 0.0
        f2 = max(0.0, c[1] - c[0]) / cj if miss + i - 2 >= RAMP_MIN_OUT else 0.0
        r1 = 1 - float(ramp[0])
        r2 = 1 - float(ramp[1]) if len(ramp) > 1 else 0.0
        return 1.0 - r1 * f1 - r2 * f2

    def opp_factor(self, p, sp):
        """How much this day's opponent scales his scoring (1.0 when the adjustment is off)."""
        if not getattr(self, "opp_on", False):
            return 1.0
        o = self.opp_team.get((p["team"], sp))
        if o is None:
            return 1.0
        f = self.opp_fit
        return f["group"].get((o, POS_GROUP.get(p.get("pos"), "F")), f["team"].get(o, 1.0))

    def fit_projection_checks(self, light=False):
        """Projection method (points, or minutes x points per minute), opponent matchups and back-to-backs: each
        is measured from this season's games before today (so backtests stay fair) and, with "auto", used only
        if replaying the season week by week showed it made projections clearly more accurate. Also sets the
        chance-of-playing recalibration. light=True (replays of availability only) skips all of it."""
        self.opp_fit = self.opp_check = self.b2b_fit = self.b2b_check = self.proj_check = None
        self.opp_on = self.b2b_on = False
        if light:
            return
        mode = lambda k_: str(self.cfg.get(k_, "auto")).lower()
        is_on = lambda m: m in ("on", "true", "yes", "1", "minutes")
        is_off = lambda m: m in ("off", "false", "no", "0", "points")
        # the checks need every past game; in backtests reuse them for a few days (they barely move day to day)
        cache = self.__dict__.setdefault("_check_cache", {})
        key = next((k_ for k_ in cache if k_ <= self.cur_sp < k_ + 7), None) if self.backtest_mode else None
        if key is None:
            key = self.cur_sp
            cache[key] = {}
        C = cache[key]
        if "df" not in C:
            k_save, self.shrink_k = getattr(self, "shrink_k", 0), 0
            C["df"] = pregame_rows(self, choice="points")
            self.shrink_k = k_save
        df = C["df"].copy() if self.backtest_mode else C.pop("df")
        self.shrink_check = None
        if len(df):
            sm = mode("small_sample_shrink")
            k0 = 0
            if not is_off(sm):
                if "shrink" not in C:
                    C["shrink"] = shrink_check(df)
                self.shrink_check = C["shrink"]
                if is_on(sm):
                    k0 = (self.shrink_check or {}).get("best") or 10
                elif self.shrink_check and self.shrink_check["helps"]:
                    k0 = self.shrink_check["best"]
            if k0 != getattr(self, "shrink_k", 0):
                self.shrink_k = k0
                self.proj_choice = None  # forces the rebuild below
            if k0:
                df["p_points"] = df[f"s_{k0}"]
            pm = mode("projection_method")
            choice = "points"
            if not is_off(pm):
                if "proj" not in C:
                    C["proj"] = projection_method_check(df)
                self.proj_check = C["proj"]
                ok = self.proj_check is not None
                if is_on(pm):
                    choice = self.proj_check["best"] if ok else (5, 1.0)
                elif ok and self.proj_check["helps"]:
                    choice = self.proj_check["best"]
            if choice != getattr(self, "proj_choice", "points") or getattr(self, "proj_choice", "points") is None:
                self.proj_choice = choice
                for p in self.P.values():
                    self._build(p)
                self.update_repl()
                self._tm_priors = None
                for p in self.P.values():
                    self._teammates(p)
            self.proj_choice = choice
            df["b"] = df[proj_col(choice)]
            om = mode("opponent_adjustment")
            if not is_off(om) and getattr(self, "opp_team", None):
                self.opp_fit = fit_opponents(df)
                if self.opp_fit and is_on(om):
                    self.opp_on = True
                elif self.opp_fit:
                    if "opp" not in C:
                        C["opp"] = opponent_check(df)
                    self.opp_check = C["opp"]
                    self.opp_on = bool(self.opp_check and self.opp_check["helps"])
            bm = mode("back_to_back_adjustment")
            if not is_off(bm):
                self.b2b_fit = fit_b2b(df)
                if self.b2b_fit and is_on(bm):
                    self.b2b_on = True
                elif self.b2b_fit:
                    if "b2b" not in C:
                        C["b2b"] = b2b_check(df)
                    self.b2b_check = C["b2b"]
                    self.b2b_on = bool(self.b2b_check and self.b2b_check["helps"])
        self._set_avail_cal(C)

    def _set_avail_cal(self, C):
        """Chance-of-playing recalibration. Live: from the last saved check (Projection accuracy or backtest).
        Backtests: fitted only on days before the replayed one."""
        self.avail_cal = None
        am = str(self.cfg.get("availability_calibration", "auto")).lower()
        if am in ("off", "false", "no", "0"):
            return
        forced = am in ("on", "true", "yes", "1")
        if not self.backtest_mode:
            chk = self.avail_saved = load_avail_check()
            if chk and chk.get("w") and (forced or chk.get("helps")):
                self.avail_cal = chk["w"]
            return
        av, saved = getattr(self, "avail_rows", None), getattr(self, "avail_saved", None)
        if av is None or not len(av) or not (forced or (saved and saved.get("helps"))):
            return
        if "avail" not in C:
            tr = av[(av.s < self.cur_sp) & (av.p > 0) & av.healthy]
            C["avail"] = (fit_logistic(avail_features(tr.p, tr.h, tr.b2b, tr.star), tr.played.values).tolist()
                          if len(tr) >= 3000 else None)
        self.avail_cal = C["avail"]

    def b2b_factor(self, p, sp):
        if not getattr(self, "b2b_on", False):
            return 1.0
        return self.b2b_fit["f"] if (sp - 1) in self.games.get(p["team"], ()) else 1.0

    def expected_missed_now(self, pid):
        """Games he is expected to miss from the current injury (an injury note's return date wins)."""
        p = self.P[pid]
        o = self.get_override(p["name"])
        if o and o.get("back") and not (o.get("until") and self.cur_sp > self.date_to_sp(o["until"])):
            back = self.date_to_sp(o["back"])
            tg = sorted(g for g in self.games.get(p["team"], ()) if self.cur_sp <= g <= self.final_sp)
            if o.get("k_post") and o.get("until"):
                end = min(self.final_sp, self.date_to_sp(o["until"]))
                base = 1 - min(0.25, 0.6 * p["miss_rate"])
                return sum(max(0.0, 1.0 - self._p_play_raw(p, g) / base) for g in tg if g <= end)
            return sum(1 for g in tg if g < back)
        s = p["inj"]
        if s == "OUT" and p.get("short_out"):
            return 1.2
        if s in ("OUT", "INJURY_RESERVE"):
            return max(2 if s == "OUT" else 8, p.get("out_streak", 0))  # expect about as long again as he has been out
        if s == "DOUBTFUL":
            return 1.0
        if s in ("DAY_TO_DAY", "QUESTIONABLE"):
            return 0.5
        return 0.0

    def avail(self, pid):
        """Share of his remaining games he should play: normal missed-game rate, minus the current injury."""
        base = 1 - min(0.25, 0.6 * self.P[pid]["miss_rate"])
        rem = self.rem_games(pid)
        if rem <= 0:
            return base
        return base * max(0.0, rem - self.expected_missed_now(pid)) / rem

    def ros(self, pid):
        """Rest-of-season value per game above replacement (day-by-day teammate-adjusted in live mode)."""
        if getattr(self, "backtest_mode", False):
            return (self.P[pid]["mean"] - self.repl) * self.avail(pid)
        return self.player_ros_profile(pid)["ros_per_game"]

    def perceived_ros_excess(self, ids):
        """Perceived regular-season excess above replacement using raw season averages (how league managers
        eyeball trade fairness for veto checks)."""
        tot = 0.0
        for i in ids:
            p_ = self.P[i]
            sa = p_["season_avg"] if (p_.get("season_avg") is not None and p_["n"] > 0) else p_["mean"]
            pr = self.player_ros_profile(i)
            tot += max(0.0, sa - self.repl) * pr["games_left"] * pr["plays_pct"]
        return tot

    def player_ros_profile(self, pid, playoff_weight=1.5):
        """Day-by-day rest-of-season trade valuation for `pid`: integrates p_play(p, sp) and teammate-adjusted
        day_mean(p, sp, ros=True) across every remaining game so short-term teammate injuries unwind cleanly
        for future healthy weeks, current injuries only penalize the games actually missed, and playoff games
        are valued at healthy playoff availability and role."""
        rc = getattr(self, "_ros_cache", None)
        if rc is None:
            rc = self._ros_cache = {}
        key = (pid, float(playoff_weight))
        if key in rc:
            return rc[key]
        p = self.P[pid]
        po = self.playoff_sps()
        rem = sorted(s for s in self.games.get(p["team"], ()) if self.cur_sp <= s <= self.final_sp)
        near_cut = self.cur_sp + 21
        val = 0.0
        reg_val = 0.0
        signed_reg = 0.0
        near_val = 0.0
        po_val = 0.0
        exp_g = 0.0
        exp_wg = 0.0
        w_sum = 0.0
        near_dm, near_n = 0.0, 0
        po_dm, po_n, po_exp = 0.0, 0, 0.0
        for sp in rem:
            pp = self.p_play(p, sp, raw=True)
            dm = self.day_mean(p, sp, ros=True)
            signed_vor = dm - self.repl
            vor = max(0.0, signed_vor)
            is_po = sp in po
            wt = playoff_weight if is_po else 1.0
            v = pp * vor * wt
            val += v
            reg_val += pp * vor
            signed_reg += pp * signed_vor
            exp_g += pp
            exp_wg += pp * wt
            w_sum += wt
            if sp < near_cut:
                near_val += pp * vor
                near_dm += dm
                near_n += 1
            if is_po:
                po_val += pp * vor
                po_dm += dm
                po_n += 1
                po_exp += pp
        base_ros = p.get("mean_ros", p["mean"])
        n_rem = len(rem)
        ros_pg = (signed_reg / n_rem) if n_rem else ((base_ros - self.repl) * self.avail(pid))
        traded_g = (sum(1 for s in p["played"] if s >= p["team_since"])
                    if p.get("team_since", 0) > 0 else None)
        out = {
            "value": val,
            "reg_value": reg_val,
            "ros_per_game": ros_pg,
            "near_val": near_val,
            "po_val": po_val,
            "proj_now": p["mean"],
            "proj_ros": base_ros,
            "proj_near": (near_dm / near_n) if near_n else base_ros,
            "proj_playoff": (po_dm / po_n) if po_n else base_ros,
            "plays_pct": (exp_g / n_rem) if n_rem else self.avail(pid),
            "po_plays_pct": (po_exp / po_n) if po_n else self.avail(pid),
            "games_left": n_rem,
            "playoff_games": po_n,
            "wgames": w_sum,
            "exp_wgames": exp_wg,
            "ros_exits": len(p.get("ros_exits") or ()),
            "traded_games": traded_g,
        }
        rc[key] = out
        return out

    def ros_adj(self, pid, se_pen=0.0):
        """Uncertainty-discounted rest-of-season value per game above replacement."""
        p = self.P[pid]
        return ((p["mean"] - se_pen * p.get("mean_se", 0.0)) - self.repl) * self.avail(pid)

    def rem_games(self, pid, start=None):
        p = self.P[pid]
        start = start if start is not None else self.cur_sp
        return sum(1 for s in self.games.get(p["team"], ()) if start <= s <= self.final_sp)

    def horizon_games(self, pid, start=None, playoff_weight=1.5, weekly_retention=0.92):
        """Churn-discounted, playoff-weighted effective remaining games after `start`.
        Future weeks decay by `weekly_retention` (fringe players don't stay on rosters all season),
        while playoff games count `playoff_weight` times."""
        p = self.P[pid]
        start = start if start is not None else self.cur_sp
        po = self.playoff_sps()
        tot = 0.0
        for s in self.games.get(p["team"], ()):
            if start <= s <= self.final_sp:
                wk_off = (s - start) // 7
                tot += (weekly_retention ** wk_off) * (playoff_weight if s in po else 1.0)
        return tot

    # ---------------- rosters and days
    def roster_ids(self, tid, incl_ir=False):
        return [e["id"] for e in self.teams[tid]["roster"] if incl_ir or e["slot"] != 13]

    def keep_set(self, keep=()):
        out = set()
        for k in list(keep) + list(self.cfg["keep"]):
            try:
                out.add(self.find(k))
            except SystemExit:
                pass
        return out

    def ids_on(self, plan, sp, tid=None):
        """Active (non-IR) roster for `tid` (default: self.me) on day sp under a plan."""
        ids = self.roster_ids(self.me if tid is None else tid)
        for a in (plan or {}).get("adds", []):
            if sp >= a["from"] and a["id"] not in ids:
                ids.append(a["id"])
        for d in (plan or {}).get("drops", []):
            if sp >= d["from"]:
                ids = [x for x in ids if x != d["id"]]
        return ids

    def ir_returns(self, w, plan=None, keep=(), tid=None):
        """Injured-reserve players due back this week for `tid` (default: self.me): from an injury note's 'back'
        date, a planned activation (--activate), or ESPN no longer listing him OUT. Coming off IR needs an open
        roster spot, so when the roster is full the plan moves an injured active player onto IR in his place, or
        else drops the least valuable player not on the keep list, the morning he returns. Returns (plan, notes)."""
        is_me = (tid is None or tid == self.me)
        tid = self.me if tid is None else tid
        sps = self.rem_sps(w)
        plan = {"adds": list((plan or {}).get("adds", [])), "drops": list((plan or {}).get("drops", []))}
        if not sps or tid not in self.teams:
            return plan, []
        planned = {a["id"]: a for a in plan["adds"]}
        keep_ids = self.keep_set(keep) if is_me else set()
        counts = ((self.L.get("settings") or {}).get("rosterSettings") or {}).get("lineupSlotCounts") or {}
        size = sum(int(v) for k, v in counts.items() if str(k) != "13") if counts else int(self.cfg.get("active_roster_size", 13))
        cap = max(size, len(self.roster_ids(tid)))
        tname = self.teams[tid]["name"]
        notes = []
        for pid in [e["id"] for e in self.teams[tid]["roster"] if e["slot"] == 13]:
            p = self.P.get(pid)
            if not p:
                continue
            o = self.get_override(p["name"]) or {}
            if pid in planned:
                sp_b = planned[pid]["from"]
            elif o.get("kind") in ("reeval", "season_out"):
                continue  # re-evaluation checkup or season-ending injury: keep on IR until cleared
            elif o.get("back"):
                sp_b = max(self.cur_sp, self.date_to_sp(o["back"]))
            elif p.get("short_out") and w > self.cur_week:
                sp_b = sps[0]
            elif p.get("espn_inj", p["inj"]) not in ("OUT", "INJURY_RESERVE"):
                sp_b = self.cur_sp
            else:
                continue  # still out with no return date
            g = [x for x in sps if x >= sp_b and x in self.games.get(p["team"], ())]
            if not g:
                continue
            sp_b = g[0]  # activate the morning of his first game back
            if pid in planned:
                planned[pid]["from"] = sp_b
            else:
                plan["adds"].append({"id": pid, "from": sp_b, "ir": True})
            when = f"before {self.label(sp_b)} games" if sp_b > self.cur_sp else "now"
            active = self.ids_on(plan, sp_b, tid=tid)
            if len(active) <= cap:
                txt = (f"Move {p['name']} off IR {when} (into an open roster spot)." if is_me
                       else f"Opponent ({tname}): {p['name']} due off IR {when} (into an open spot).")
                notes.append({"sp": sp_b, "text": txt, "opp": not is_me})
                continue
            hurt = [i for i in active if i != pid and self.P.get(i) and self.P[i]["inj"] in ("OUT", "INJURY_RESERVE")
                    and self.p_play(self.P[i], sp_b) <= 0.1]
            if hurt:
                h = min(hurt, key=lambda i: sum(self.p_play(self.P[i], x) for x in sps if x >= sp_b))
                plan["drops"].append({"id": h, "from": sp_b, "ir": True})
                txt = (f"Move {p['name']} off IR {when} and put {self.P[h]['name']} (out) on IR in his place." if is_me
                       else f"Opponent ({tname}): {p['name']} due off IR {when} (swaps with {self.P[h]['name']} on IR).")
                notes.append({"sp": sp_b, "text": txt, "opp": not is_me})
            else:
                cands = [i for i in active if i != pid and i not in keep_ids]
                if not cands:
                    notes.append({"sp": sp_b, "text": f"{p['name']} is due off IR {when}, but everyone else is "
                                                      f"on your keep list: choose who to drop.", "opp": not is_me})
                    continue
                d = min(cands, key=self.ros)
                plan["drops"].append({"id": d, "from": sp_b, "forced": True})
                txt = (f"Move {p['name']} off IR {when}: your roster is full, so drop {self.P[d]['name']} (least valuable not on your keep list)." if is_me
                       else f"Opponent ({tname}): assumed to activate {p['name']} off IR {when} and drop {self.P[d]['name']}.")
                notes.append({"sp": sp_b, "text": txt, "opp": not is_me})
        return plan, notes

    def opp_ir_plan(self, w, opp=None):
        """Auto-activation plan for an opponent's returning IR stars in live/future weeks (skipped in backtests)."""
        opp = self.opp_of(w) if opp is None else opp
        if opp is None or getattr(self, "backtest_mode", False) or w < self.cur_week:
            return None, []
        pl, notes = self.ir_returns(w, None, keep=(), tid=opp)
        return (pl if (pl["adds"] or pl["drops"]) else None), notes

    def future_ir_plan(self, w, tid=None, min_p=0.40):
        """Auto-activation plan for future-week and playoff simulations: activates non-season_out IR stars
        on their first game in week `w` with p_play >= min_p, dropping the team's lowest-ROS active player."""
        tid = self.me if tid is None else tid
        if tid not in self.teams:
            return None, []
        sps = self.week_sps(w)
        adds, drops, notes = [], [], []
        act = [e["id"] for e in self.teams[tid]["roster"] if e["slot"] != 13 and e["id"] in self.P]
        irs = [e["id"] for e in self.teams[tid]["roster"] if e["slot"] == 13 and e["id"] in self.P]
        act_sorted = sorted(act, key=lambda i: self.player_ros_profile(i)["ros_per_game"])
        used_drops = set()
        for pid in irs:
            p = self.P[pid]
            o = self.get_override(p["name"]) or {}
            if o.get("kind") == "season_out":
                continue
            g = [s for s in sps if s in self.games.get(p["team"], ()) and self.p_play(p, s) >= min_p]
            if not g:
                continue
            sp_on = g[0]
            adds.append({"id": pid, "from": sp_on, "ir": True})
            drop_id = next((i for i in act_sorted if i not in used_drops), None)
            if drop_id is not None:
                used_drops.add(drop_id)
                drops.append({"id": drop_id, "from": sp_on, "forced": True})
                notes.append(f"activate {p['name']} (drop {self.P[drop_id]['name']})")
            else:
                notes.append(f"activate {p['name']}")
        pl = {"adds": adds, "drops": drops} if (adds or drops) else None
        return pl, notes

    def pool_ids(self, plan):
        ids = self.roster_ids(self.me)
        for a in (plan or {}).get("adds", []):
            if a["id"] not in ids:
                ids.append(a["id"])
        for d in (plan or {}).get("drops", []):
            ids = [x for x in ids if x != d["id"]]
        return ids

    def day_list(self, tid, sp, plan=None, ids=None):
        if ids is None and sp == self.cur_sp and tid in getattr(self, "pending", {}):
            ids = [e["id"] for e in self.teams[tid]["roster_today"] if e["slot"] != 13]
        ids = list(ids) if ids is not None else self.roster_ids(tid)
        for a in (plan or {}).get("adds", []):
            if sp >= a["from"] and a["id"] not in ids:
                ids.append(a["id"])
        for d in (plan or {}).get("drops", []):
            if sp >= d["from"]:
                ids = [x for x in ids if x != d["id"]]
        slots, out = self.slots, []
        for pid in ids:
            p = self.P.get(pid)
            if not p or sp not in self.games.get(p["team"], ()):
                continue
            if sp == self.cur_sp:
                st = self.live_state(p["team"])
                started = (st["state"] != "pre") if st else (sp in p["logs"])
                if started:  # game in progress or over: lineup locked, points so far are in the live score
                    e = next((e for e in self.teams[tid].get("roster_today", self.teams[tid]["roster"])
                              if e["id"] == pid), None)
                    lg = p["logs"].get(sp, {"min": 0})
                    if e and e["slot"] < 12 and (lg["min"] > 0 or (st and st["state"] == "in")):
                        slots -= 1
                    continue
            v = self._cache.get((pid, sp))
            if v is None:
                v = self._cache[(pid, sp)] = (self.p_play(p, sp), self.day_mean(p, sp))
            out.append({"id": pid, "p": v[0], "m": v[1], "sd": p["sd"], "se": p.get("mean_se", 0.0)})
        out.sort(key=lambda x: -x["m"])
        return out, max(0, slots)

    def day_exp(self, dl):
        lst, slots = dl
        e, g, _ = poisson_binomial_topk([x["p"] for x in lst], [x["m"] for x in lst], slots)
        return e, g

    def exp_pts(self, tid, sps, plan=None):
        return sum(self.day_exp(self.day_list(tid, sp, plan))[0] for sp in sps)

    # ---------------- matchup
    def matchup_entry(self, w):
        for m in self.L["schedule"]:
            if m.get("matchupPeriodId") == w and self.me in (m.get("home", {}).get("teamId"), m.get("away", {}).get("teamId")):
                return m
        return None

    def opp_of(self, w):
        m = self.matchup_entry(w)
        if not m:
            return None
        return m["away"]["teamId"] if m["home"]["teamId"] == self.me else m["home"]["teamId"]

    def cur_scores(self, w):
        if w != self.cur_week or self.backtest_mode:
            return 0.0, 0.0
        m = self.matchup_entry(w)
        if not m:
            return 0.0, 0.0
        a, b = (m["home"], m["away"]) if m["home"]["teamId"] == self.me else (m["away"], m["home"])
        val = lambda t: t.get("totalPointsLive") if t.get("totalPointsLive") is not None else t.get("totalPoints", 0)
        return float(val(a) or 0), float(val(b) or 0)

    def scored_by_day(self, w):
        """Points each side has scored so far this week, by day (today's is live). {sp: (you, opponent)}."""
        if w != self.cur_week or self.backtest_mode:
            return {}
        m = self.matchup_entry(w)
        if not m:
            return {}
        a, b = (m["home"], m["away"]) if m["home"]["teamId"] == self.me else (m["away"], m["home"])
        pa, pb = a.get("pointsByScoringPeriod") or {}, b.get("pointsByScoringPeriod") or {}
        out = {}
        for sp in self.week_sps(w):
            if sp > self.cur_sp:
                break
            if str(sp) in pa or str(sp) in pb or sp in pa or sp in pb:
                out[sp] = (float(pa.get(str(sp), pa.get(sp, 0)) or 0), float(pb.get(str(sp), pb.get(sp, 0)) or 0))
        return out

    def stream_estimate(self, tid):
        """Points a team adds per full week through its own pickups. Uses, in order: what the backtest
        measured before this week (backtest mode), what the last backtest measured (saved), or the
        team's average pickups per week times a typical value per pickup."""
        est = getattr(self, "stream_est", None)
        if est is not None:
            return est.get(tid, self.cfg["opp_stream_default"])
        if not hasattr(self, "_stream_cache"):
            self._stream_cache = {}
            try:
                with open(STREAM_CACHE) as f:
                    c = json.load(f)
                if c.get("league_id") == self.cfg["league_id"] and c.get("season") == self.cfg["season"]:
                    self._stream_cache = {int(k): v for k, v in c["teams"].items()}
            except (OSError, ValueError, KeyError):
                pass
        if tid in self._stream_cache:
            return self._stream_cache[tid]
        past = [v for k, v in self.teams[tid].get("acq", {}).items() if str(k).isdigit() and 2 <= int(k) < self.cur_week]
        if past:
            return float(np.mean(past)) * self.cfg["opp_points_per_move"]
        return self.cfg["opp_stream_default"]

    def opp_stream_gain(self, tid, w, from_sp=None):
        """Expected points from a team's pickups over the rest of week w (share of the week's game days left)."""
        if not self.cfg.get("model_opp_streaming", True):
            return 0.0
        all_days = [s_ for s_ in self.week_sps(w) if any(s_ in g for g in self.games.values())]
        left = [s_ for s_ in self.rem_sps(w, from_sp) if s_ in all_days]
        return self.stream_estimate(tid) * (len(left) / len(all_days)) if all_days else 0.0

    def simulate(self, w, plan_me=None, plan_op=None, n=None, from_sp=None, seed=7, keep_players=False,
                 calibrate_plan=True, opp=None):
        n = n or self.cfg["simulations"]
        rng = np.random.default_rng(seed)
        opp = self.opp_of(w) if opp is None else opp
        eff_plan_me, _ = (plan_me, []) if plan_me is not None else self.opp_ir_plan(w, self.me)
        eff_plan_op, opp_ir_notes = (plan_op, []) if plan_op is not None else self.opp_ir_plan(w, opp)
        sps = self.rem_sps(w, from_sp)
        c = (0.0, 0.0) if (from_sp and from_sp > self.cur_sp) else self.cur_scores(w)
        me_tot, op_tot = np.full(n, c[0]), np.full(n, c[1])
        days, player_pts = [], {}
        week_offsets, h_state = {}, {}
        for sp in sps:
            dl_me = self.day_list(self.me, sp, eff_plan_me)
            dl_op = self.day_list(opp, sp, eff_plan_op) if opp is not None else ([], 0)
            day_ctx = {"sp": sp, "av": {}, "game_shocks": {}, "team_shocks": {}, "h_state": h_state}
            # Pre-sample availability for both sides on day `sp` so teammate boosts share exact game outcomes
            for dl in (dl_me, dl_op):
                for x in dl[0]:
                    if x["id"] not in day_ctx["av"]:
                        day_ctx["av"][x["id"]] = (x["p"], self._sample_av(x["id"], x["p"], n, rng, h_state))
            a, pa = self._sim_day(dl_me, n, rng, week_offsets, day_ctx)
            b, _ = self._sim_day(dl_op, n, rng, week_offsets, day_ctx) if opp is not None else (np.zeros(n), {})
            me_tot += a
            op_tot += b
            days.append((sp, a, b))
            if keep_players:
                for pid, arr in pa.items():
                    player_pts[pid] = player_pts.get(pid, 0) + arr
        # Realistic planned-move execution: scale planned non-IR streaming gains by calibrated gain_ratio
        # and stochastic future-day pickup survival (today's moves can't be sniped; future adds can).
        if calibrate_plan and plan_me and sps:
            adds = [a for a in plan_me.get("adds", []) if not a.get("ir")]
            if adds:
                base_e = self.exp_pts(self.me, sps)
                full_e = self.exp_pts(self.me, sps, plan_me)
                raw_gain = max(0.0, full_e - base_e)
                gr = getattr(self, "gain_ratio", 1.0)
                if raw_gain > 0 and (gr < 0.999 or any(a["from"] > self.cur_sp for a in adds)):
                    rng_p = np.random.default_rng(seed + 1009)
                    w_tot = 0.0
                    surv = np.zeros(n)
                    for a in adds:
                        pid = a["id"]
                        p_a = self.P.get(pid)
                        if not p_a:
                            continue
                        di = max(0, a["from"] - self.cur_sp)
                        eg = sum(self.p_play(p_a, s) * self.day_mean(p_a, s)
                                 for s in sps if s >= a["from"] and s in self.games.get(p_a["team"], ()))
                        if eg <= 0:
                            continue
                        above = max(0.0, p_a["mean"] - (self.repl - 3.0))
                        rate = min(0.16, 0.02 + 0.02 * above)
                        p_ok = 1.0 if di == 0 else (1.0 - rate) ** di
                        surv += eg * (rng_p.random(n) < p_ok)
                        w_tot += eg
                    frac_kept = (surv / w_tot) if w_tot > 0 else np.ones(n)
                    me_tot = me_tot + raw_gain * (gr * frac_kept - 1.0)
        g = self.opp_stream_gain(opp, w, from_sp) if (opp is not None and plan_op is None) else 0.0
        if g > 0:  # the opponent's own future pickups, which aren't on their roster yet
            op_tot += rng.normal(g, 0.7 * g, n)
        live = {"me": [], "op": []}
        if self.cur_sp in sps and not (from_sp and from_sp > self.cur_sp):
            live = {"me": self.live_remaining(self.me), "op": self.live_remaining(opp) if opp is not None else []}
            di = next((i for i, d in enumerate(days) if d[0] == self.cur_sp), None)
            for side, tot in (("me", me_tot), ("op", op_tot)):
                for x in live[side]:
                    arr = np.maximum(-3, x["m"] + x["sd"] * rng.standard_normal(n)) * (rng.random(n) < x["p"])
                    tot += arr
                    if di is not None:  # count it in today's points too (charts and per-day columns)
                        sp_, a_, b_ = days[di]
                        days[di] = (sp_, a_ + arr, b_) if side == "me" else (sp_, a_, b_ + arr)
                    if keep_players and side == "me":
                        player_pts[x["id"]] = player_pts.get(x["id"], 0) + arr
        margin = me_tot - op_tot
        return {"opp": opp, "cur": c, "me": me_tot, "op": op_tot, "margin": margin, "opp_stream": g,
                "win": float((margin > 0).mean() + 0.5 * (margin == 0).mean()),
                "days": days, "player_pts": player_pts, "sps": sps, "live": live,
                "plan_op": eff_plan_op, "opp_ir_notes": opp_ir_notes}

    @staticmethod
    def _sample_av(pid, prob, n, rng, h_state):
        """Sample availability using a latent AR(1) Gaussian health state across the week so injuries
        persist across consecutive games while preserving exact marginal P(play) == prob."""
        if prob <= 0.0:
            return np.zeros(n, dtype=bool)
        if prob >= 1.0:
            return np.ones(n, dtype=bool)
        prev = h_state.get(pid)
        if prev is None:
            h = rng.standard_normal(n)
        else:
            h = SIM_AVAIL_PHI * prev + float(np.sqrt(1.0 - SIM_AVAIL_PHI ** 2)) * rng.standard_normal(n)
        h_state[pid] = h
        return h < _norm_ppf(prob)

    def _sim_day(self, dl, n, rng, week_offsets=None, day_ctx=None):
        lst, slots = dl
        if not lst or slots == 0:
            return np.zeros(n), {}
        k = len(lst)
        m = np.array([x["m"] for x in lst])[:, None]
        s = np.array([x["sd"] for x in lst])[:, None]
        if week_offsets is not None:
            off = np.zeros((k, n))
            for i, x in enumerate(lst):
                se = x.get("se", 0.0)
                if se > 0:
                    arr = week_offsets.get(x["id"])
                    if arr is None:
                        arr = week_offsets[x["id"]] = se * rng.standard_normal(n)
                    off[i] = arr
        else:
            off = 0.0
        if day_ctx is not None:
            sp = day_ctx["sp"]
            av_map = day_ctx["av"]
            h_state = day_ctx["h_state"]
            g_shocks, t_shocks = day_ctx["game_shocks"], day_ctx["team_shocks"]
            opp_team = getattr(self, "opp_team", {}) or {}
            av = np.empty((k, n), dtype=bool)
            tm_shift = np.zeros((k, n))
            eps = np.empty((k, n))
            z_ind = rng.standard_normal((k, n))
            w_g = float(np.sqrt(SIM_RHO_GAME))
            w_t = float(np.sqrt(max(0.0, SIM_RHO_TEAM - SIM_RHO_GAME)))
            w_i = float(np.sqrt(max(0.0, 1.0 - SIM_RHO_TEAM)))
            w_t_only = float(np.sqrt(SIM_RHO_TEAM))
            for i, x in enumerate(lst):
                pid = x["id"]
                if pid not in av_map:
                    av_map[pid] = (x["p"], self._sample_av(pid, x["p"], n, rng, h_state))
                av[i] = av_map[pid][1]
                # Couple teammate deltas to simulated absences in this exact world (zero-mean adjustment)
                p_rec = self.P.get(pid)
                if p_rec:
                    for t in p_rec.get("tm") or ():
                        qid = t["q"]
                        q_rec = self.P.get(qid)
                        if not q_rec or sp not in self.games.get(q_rec["team"], ()):
                            continue
                        if qid in av_map:
                            pq, av_q = av_map[qid]
                        else:
                            pq = self.p_play(q_rec, sp)
                            if not (0.0 < pq < 1.0):
                                continue
                            av_q = self._sample_av(qid, pq, n, rng, h_state)
                            av_map[qid] = (pq, av_q)
                        if 0.0 < pq < 1.0:
                            tm_shift[i] += t["delta"] * (pq - av_q)
                    tm = p_rec["team"]
                    t_sh = t_shocks.get(tm)
                    if t_sh is None:
                        t_sh = t_shocks[tm] = rng.standard_normal(n)
                    op_tm = opp_team.get((tm, sp))
                    if op_tm is not None:
                        gk = (tm, op_tm) if tm < op_tm else (op_tm, tm)
                        g_sh = g_shocks.get(gk)
                        if g_sh is None:
                            g_sh = g_shocks[gk] = rng.standard_normal(n)
                        eps[i] = w_g * g_sh + w_t * t_sh + w_i * z_ind[i]
                    else:
                        eps[i] = w_t_only * t_sh + w_i * z_ind[i]
                else:
                    eps[i] = z_ind[i]
        else:
            p = np.array([x["p"] for x in lst])[:, None]
            av = rng.random((k, n)) < p
            tm_shift = 0.0
            eps = rng.standard_normal((k, n))
        start = av & (np.cumsum(av, axis=0) <= slots)
        pts = np.maximum(-5, m + tm_shift + off + s * eps) * start
        return pts.sum(0), {x["id"]: pts[i] for i, x in enumerate(lst)}

    def need(self, day_sp, w=None):
        w = w or self.cur_week
        after = self.simulate(w, n=self.cfg["simulations"], from_sp=day_sp + 1)
        me, op = self.cur_scores(w)
        cur = me - op
        opp = self.opp_of(w)
        de = self.day_exp(self.day_list(self.me, day_sp))[0] - (self.day_exp(self.day_list(opp, day_sp))[0] if opp is not None else 0.0)
        if day_sp == self.cur_sp:  # the rest of games already in progress
            de += sum(x["p"] * x["m"] for x in self.live_remaining(self.me))
            if opp is not None:
                de -= sum(x["p"] * x["m"] for x in self.live_remaining(opp))
        mu, sd = after["margin"].mean(), after["margin"].std()
        z = {10: -1.2816, 25: -0.6745, 50: 0.0, 75: 0.6745}
        return {"current_margin": cur, "expected_day_margin": de, "after_mean": mu, "after_sd": sd,
                "needed": {k: sd * v - cur - mu for k, v in z.items()}}

    # ---------------- streaming
    def fa_bar(self):
        v = sorted((self.ros(p["id"]) for p in self.P.values()
                    if p["fa"] and p.get("espn_inj", p["inj"]) == "ACTIVE"), reverse=True)
        return v[2] if len(v) > 2 else 0.0

    def excess_se(self, pid, baseline=2.5):
        """Posterior mean uncertainty above a typical veteran baseline (penalizes only small-sample outliers)."""
        return max(0.0, self.P[pid].get("mean_se", 0.0) - baseline)

    def long_term_cost(self, d, c):
        p_c = self.P[c]
        ros_c = ((p_c["mean"] - 0.5 * self.excess_se(c)) - self.repl) * self.avail(c)
        return max(0.0, self.ros(d) - max(ros_c, self.fa_bar())) * self.horizon_games(d, self.cur_sp + 8)

    def candidate_pool(self, sps, exclude=(), max_cand=40):
        """Schedule-aware free-agent candidate pool: keeps all top `max_cand` FAs by per-game mean
        plus up to 10 additional high-volume streamers by weekly expected points (never evicting top-PPG FAs)."""
        elig = [p for p in self.P.values() if p["fa"] and not p["waivers"] and p["id"] not in exclude
                and any(s in self.games.get(p["team"], ()) and self.p_play(p, s) > 0 for s in sps)]
        by_mean = sorted(elig, key=lambda p: -p["mean"])
        out = by_mean[:max_cand]
        if len(elig) <= max_cand:
            return out
        seen = {p["id"] for p in out}
        rest = [p for p in elig if p["id"] not in seen]
        wk_val = {p["id"]: sum(self.p_play(p, s) * self.day_mean(p, s)
                               for s in sps if s in self.games.get(p["team"], ())) for p in rest}
        out.extend(sorted(rest, key=lambda p: -wk_val[p["id"]])[:10])
        return out

    def matchup_leverage(self, w, base_plan=None):
        """How sensitive this week's win probability is to each extra point (1.0 when 50/50, down to 0.35
        in blowouts). Computed analytically in <1 ms so daily re-planning and MILP can adapt move bars."""
        opp = self.opp_of(w)
        if opp is None:
            return 1.0
        sps = self.rem_sps(w)
        c = self.cur_scores(w)
        me_pl, _ = (base_plan, []) if base_plan is not None else self.opp_ir_plan(w, self.me)
        op_pl, _ = self.opp_ir_plan(w, opp)
        me_e = c[0] + self.exp_pts(self.me, sps, me_pl)
        op_e = c[1] + self.exp_pts(opp, sps, op_pl) + self.opp_stream_gain(opp, w)
        if self.cur_sp in sps:
            me_e += sum(x["p"] * x["m"] for x in self.live_remaining(self.me))
            op_e += sum(x["p"] * x["m"] for x in self.live_remaining(opp))
        var = 0.0
        for tid, pl in ((self.me, me_pl), (opp, op_pl)):
            for sp in sps:
                lst, slots = self.day_list(tid, sp, pl)
                for x in lst[:slots]:
                    sd_ = x["sd"]
                    se_ = x.get("se", 0.0)
                    var += x["p"] * (sd_ * sd_ + se_ * se_) + x["p"] * (1.0 - x["p"]) * (x["m"] ** 2)
        sd_tot = max(55.0, float(np.sqrt(max(1.0, var))))
        z = abs(me_e - op_e) / sd_tot
        return max(0.65, float(np.exp(-0.5 * z * z)))

    def snipe_penalty(self, pid, di):
        """Expected points lost to waiver competition when deferring an add of `pid` by `di` days."""
        if di <= 0:
            return 0.0
        above = max(0.0, self.P[pid]["mean"] - (self.repl - 3.0))
        rate = min(0.16, 0.02 + 0.02 * above)
        p_gone = 1.0 - (1.0 - rate) ** di
        return p_gone * max(0.0, self.P[pid]["mean"] - (self.repl - 5.0)) * 0.6

    @staticmethod
    def merge(a, b):
        return {"adds": (a or {}).get("adds", []) + (b or {}).get("adds", []),
                "drops": (a or {}).get("drops", []) + (b or {}).get("drops", [])}

    def rank_moves(self, w, base_plan=None, keep=(), drops=None, max_cand=40, top_sim=20, n=None, include_bad=False):
        n = n or self.cfg["streamer_simulations"]
        sps = self.rem_sps(w)
        base_days = {sp: self.day_exp(self.day_list(self.me, sp, base_plan))[0] for sp in sps}
        bs = self.simulate(w, base_plan, n=n) if top_sim else None
        keep_ids = set()
        for k in list(keep) + list(self.cfg["keep"]):
            try:
                keep_ids.add(self.find(k))
            except SystemExit:
                pass
        taken = {a["id"] for a in (base_plan or {}).get("adds", [])}
        if drops:
            dc = [self.find(d) for d in drops]
        else:
            dc = sorted((i for i in self.pool_ids(base_plan) if i not in keep_ids), key=self.ros)[:5]
        cands = self.candidate_pool(sps, exclude=taken, max_cand=max_cand)
        best = {}
        for d in dc:
            added = next((a for a in (base_plan or {}).get("adds", []) if a["id"] == d), None)
            for s in sps:
                if added and s <= added["from"]:
                    continue
                di = max(0, s - sps[0])
                for c in cands:
                    if not any(x >= s and x in self.games.get(c["team"], ()) for x in sps):
                        continue
                    plan = self.merge(base_plan, {"adds": [{"id": c["id"], "from": s}], "drops": [{"id": d, "from": s}]})
                    g = sum(self.day_exp(self.day_list(self.me, x, plan))[0] - base_days[x] for x in sps if x >= s)
                    # waiver competition penalty for deferred adds (gain_ratio already calibrates weekly PPG)
                    g -= self.snipe_penalty(c["id"], di)
                    g *= getattr(self, "gain_ratio", 1.0)  # what moves like this really delivered (backtests)
                    k = (d, c["id"])
                    if k not in best or g > best[k]["gain"]:
                        best[k] = {"drop": d, "add": c["id"], "from": s, "gain": g, "plan": plan}
        rows = list(best.values())
        for r in rows:
            r["ltc"] = self.long_term_cost(r["drop"], r["add"])
            r["worth_it"] = r["gain"] - r["ltc"] > 0
        pool = [r for r in rows if include_bad or r["worth_it"]]
        pool.sort(key=lambda r: (not r["worth_it"], -r["gain"]))
        fav = bs["win"] >= 0.5 if bs else True
        for r in pool[:top_sim]:
            r["win"] = self.simulate(w, r["plan"], n=n)["win"]
        for r in pool[top_sim:]:
            r["win"] = np.nan
        simmed = [r for r in pool if not np.isnan(r["win"])]
        simmed.sort(key=lambda r: (-round(r["win"], 2),
                                   self.P[r["add"]]["sd"] if fav else -self.P[r["add"]]["sd"], -r["gain"]))
        simmed.sort(key=lambda r: not r["worth_it"])  # stable: keeps win order inside each group
        rest = [r for r in pool if np.isnan(r["win"])]
        rest.sort(key=lambda r: -r["gain"])
        return {"baseline": bs, "favored": fav, "drop_pool": dc, "ranked": simmed + rest,
                "all": rows}

    def moves_left(self, w):
        """Moves the planners may use: what's left under the league's limit, capped at 'max_planned_moves'
        (with no limit, the cost per move and the long-term cost of drops keep the plans sensible)."""
        cap = int(self.cfg.get("max_planned_moves", 10))
        lim = self.move_limit(w)
        if lim is None:
            return cap
        return max(0, min(cap, lim - int(self.teams[self.me]["acq"].get(str(w), 0))))

    def plan(self, w, moves=None, base_plan=None, keep=(), min_gain=8):
        left = self.moves_left(w)
        moves = left if moves is None else max(0, min(moves, left))
        p, steps = base_plan, []
        start = self.simulate(w, p, seed=99)
        for _ in range(moves):
            eff_bar = min_gain / self.matchup_leverage(w, p)
            res = self.rank_moves(w, p, keep=keep)
            ranked = [r for r in res["ranked"] if not np.isnan(r["win"])]
            if not ranked or ranked[0]["gain"] < eff_bar:
                break
            p = ranked[0]["plan"]
            steps.append(ranked[0])
        end = self.simulate(w, p, seed=99)
        return {"start": start, "end": end, "steps": sorted(steps, key=lambda r: r["from"]), "plan": p, "moves": moves}

    def plan_beam(self, w, moves=None, base_plan=None, keep=(), beam=5, expand=5, min_gain=8, n=None):
        """Joint search over combinations of moves. Each round, every plan in the beam is extended
        with its best few next moves; every combination is scored by simulated win chance (same
        random seed for all, so they are compared on the same simulated weeks), and the best few
        combinations are kept. Unlike the greedy planner it can take a move that looks worse
        alone but works better together with later moves."""
        n = n or self.cfg["streamer_simulations"]
        left = self.moves_left(w)
        moves = left if moves is None else max(0, min(moves, left))

        def score(state):
            return (round(state["win"], 2), state["margin"])

        def evaluate(plan):
            sm = self.simulate(w, plan, n=n, seed=11)
            return float(sm["win"]), float(sm["margin"].mean()), float(sm["margin"].std())

        win, mar, sd = evaluate(base_plan)
        root = {"plan": base_plan, "steps": [], "win": win, "margin": mar, "sd": sd}
        beams, best, seen, tried = [root], root, set(), 0
        for _ in range(moves):
            children = []
            for b in beams:
                eff_bar = min_gain / self.matchup_leverage(w, b["plan"])
                res = self.rank_moves(w, b["plan"], keep=keep, top_sim=0)
                options = [r for r in res["ranked"] if r["worth_it"] and r["gain"] >= eff_bar][:expand]
                for r in options:
                    key = (frozenset((a["id"], a["from"]) for a in r["plan"]["adds"]),
                           frozenset((d["id"], d["from"]) for d in r["plan"]["drops"]))
                    if key in seen:
                        continue
                    seen.add(key)
                    children.append({"plan": r["plan"], "steps": b["steps"] + [r]})
            if not children:
                break
            for c in children:
                c["win"], c["margin"], c["sd"] = evaluate(c["plan"])
                tried += 1
            children.sort(key=score, reverse=True)
            beams = children[:beam]
            if score(beams[0]) > score(best):
                best = beams[0]
        # re-check the winner on fresh simulations: picking the best of many noisy scores overstates it
        for st in (root, best):
            sm = self.simulate(w, st["plan"], n=max(n, 4000), seed=99)
            st["win"], st["margin"] = float(sm["win"]), float(sm["margin"].mean())
        return {"start": root, "best": best, "steps": sorted(best["steps"], key=lambda r: r["from"]),
                "plan": best["plan"], "moves": moves, "combos_tested": tried}

    def plan_milp(self, w, moves=None, base_plan=None, keep=(), max_cand=40, min_gain=8, n=None, sims=True,
                  time_limit=20):
        """Integer program: the add/drop plan with the most expected points this week, found exactly.

        Variables, for every player who could be on the roster (current roster, planned adds, top free
        agents) and every remaining day: on_roster, added_today, starts. Rules: roster size stays the
        same, at most `moves` adds, the 10 lineup slots are filled in expectation (each starter uses up
        his chance of playing), dropped players can't come back, keep-list players stay. Objective:
        expected points, minus `min_gain` per move (same bar as the other planners), minus the
        rest-of-season value lost by dropping good players that this week's adds don't replace."""
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import lil_matrix
        n = n or self.cfg["streamer_simulations"]
        left = self.moves_left(w)
        moves = left if moves is None else max(0, min(moves, left))
        sps = self.rem_sps(w)
        start = self.simulate(w, base_plan, seed=99) if sims else None
        if moves == 0 or not sps:
            return {"start": start, "end": start, "steps": [], "plan": base_plan, "moves": moves, "status": "no days left"}
        keep_ids = set()
        for k in list(keep) + list(self.cfg["keep"]):
            try:
                keep_ids.add(self.find(k))
            except SystemExit:
                pass
        base_adds = {a["id"]: a["from"] for a in (base_plan or {}).get("adds", [])}
        base_drops = {d["id"]: d["from"] for d in (base_plan or {}).get("drops", [])}
        roster = self.roster_ids(self.me)
        cands = [p["id"] for p in self.candidate_pool(sps, exclude=base_adds, max_cand=max_cand)]
        cand_set = set(cands)
        players = list(dict.fromkeys(roster + list(base_adds) + cands))
        # like the other planners, only the 5 least valuable roster players may be dropped
        droppable = set(sorted((i for i in self.pool_ids(base_plan) if i not in keep_ids), key=self.ros)[:5])
        eff_min_gain = min_gain / self.matchup_leverage(w, base_plan)
        D = len(sps)
        idx = {}
        for kind in ("x", "a", "s"):
            for pi, pid in enumerate(players):
                for di in range(D):
                    idx[(kind, pi, di)] = len(idx)
        # Continuous credit indicator u_c for each candidate FA: u_c <= x_{c, last} and u_c <= sum_di w_di * a_{c, di}
        # Prevents speculative future-day adds from writing full LTV IOUs to drop core starters today.
        u_idx = {}
        for pi, pid in enumerate(players):
            if pid in cand_set:
                u_idx[pi] = len(idx) + len(u_idx)
        Z = len(idx) + len(u_idx)  # one extra variable: long-term value lost
        nv = Z + 1
        c = np.zeros(nv)
        lb, ub = np.zeros(nv), np.ones(nv)
        ub[Z] = np.inf
        integrality = np.ones(nv)
        for u in u_idx.values():
            integrality[u] = 0
        integrality[Z] = 0

        fa_bar = self.fa_bar()
        h_after = lambda pid: self.horizon_games(pid, sps[-1] + 1)
        ltv_drop = {pid: max(0.0, self.ros(pid) - fa_bar) * h_after(pid) for pid in players}
        ltv_cred = {}
        for pid in players:
            p_ = self.P[pid]
            ros_c = ((p_["mean"] - 0.75 * self.excess_se(pid)) - self.repl) * self.avail(pid)
            ltv_cred[pid] = max(0.0, ros_c - fa_bar) * h_after(pid)
        day_w = (1.0, 0.50, 0.0)
        slots = {}
        for di, sp in enumerate(sps):
            slots[di] = self.day_list(self.me, sp, base_plan)[1]
        rows, lo, hi = [], [], []
        A = lil_matrix((14 * len(players) * D + 4 * len(players) + 4 * D + 4, nv))
        r = 0

        def add_row(coefs, l, h):
            nonlocal r
            for j, v in coefs:
                A[r, j] = v
            lo.append(l)
            hi.append(h)
            r += 1

        gr = getattr(self, "gain_ratio", 1.0)
        for pi, pid in enumerate(players):
            p = self.P[pid]
            on_roster0 = pid in roster
            is_cand = pid in cand_set
            for di, sp in enumerate(sps):
                x, a, st = idx[("x", pi, di)], idx[("a", pi, di)], idx[("s", pi, di)]
                integrality[st] = 0  # starting is fractional: an expected share of a slot
                # expected points if he starts (excess-uncertainty haircut on small-sample FAs)
                plays = sp in self.games.get(p["team"], ()) and not (sp == self.cur_sp and sp in p["logs"])
                if plays:
                    v = self._cache.get((pid, sp))
                    if v is None:
                        v = self._cache[(pid, sp)] = (self.p_play(p, sp), self.day_mean(p, sp))
                    pp, mm = v
                else:
                    pp, mm = 0.0, 0.0
                c[st] = -pp * mm
                if pp <= 0:
                    ub[st] = 0
                add_row([(st, 1), (x, -1)], -np.inf, 0)  # start only if on the roster
                # roster continuity: on today <= on yesterday + added today
                if di == 0:
                    add_row([(x, 1), (a, -1)], -np.inf, 1 if on_roster0 else 0)
                else:
                    add_row([(x, 1), (idx[("x", pi, di - 1)], -1), (a, -1)], -np.inf, 0)
                # who can be added: only free agents (planned adds are fixed below)
                if not is_cand:
                    ub[a] = 0
                else:
                    # leverage-adjusted move bar + waiver-competition penalty for deferring good FAs
                    c[a] += (eff_min_gain / gr) + self.snipe_penalty(pid, di)
                # planned changes and the keep list
                if pid in base_adds:
                    if sp >= base_adds[pid]:
                        lb[x] = 1
                        ub[a] = 1  # the planned add itself is free (not one of the moves)
                        c[a] = 0
                    else:
                        ub[x] = 0
                if pid in base_drops and sp >= base_drops[pid]:
                    ub[x] = 0
                elif on_roster0 and (pid in keep_ids or pid not in droppable):
                    lb[x] = 1
        # a dropped player goes to waivers, so each free agent can be added at most once this week
        last = D - 1
        for pi, pid in enumerate(players):
            if pid in cand_set:
                add_row([(idx[("a", pi, di)], 1) for di in range(D)], 0, 1)
                u = u_idx[pi]
                add_row([(u, 1), (idx[("x", pi, last)], -1)], -np.inf, 0)
                w_coefs = [(u, 1)]
                for di in range(D):
                    wd = day_w[di] if di < len(day_w) else day_w[-1]
                    if wd > 0:
                        w_coefs.append((idx[("a", pi, di)], -wd))
                add_row(w_coefs, -np.inf, 0)
        # planned adds don't use up moves
        add_row([(idx[("a", pi, di)], 1) for pi, pid in enumerate(players) if pid in cand_set for di in range(D)], 0, moves)
        for di, sp in enumerate(sps):
            size = max(len(roster), len(self.day_list_ids(sp, base_plan)))  # open spots can be filled
            add_row([(idx[("x", pi, di)], 1) for pi in range(len(players))], -np.inf, size)
            # lineup: expected starters fill at most the open slots
            coefs = []
            for pi, pid in enumerate(players):
                v = self._cache.get((pid, sp))
                if v and v[0] > 0:
                    coefs.append((idx[("s", pi, di)], v[0]))
            add_row(coefs, -np.inf, slots[di])
        # long-term value lost: Z >= churn-discounted value of dropped roster players - time-weighted FA credit
        coefs = [(Z, -1)]
        const = 0.0
        for pi, pid in enumerate(players):
            if pid in roster and pid not in base_drops:
                coefs.append((idx[("x", pi, last)], -ltv_drop[pid]))
                const += ltv_drop[pid]
            elif pid in cand_set:
                coefs.append((u_idx[pi], -ltv_cred[pid]))
        add_row(coefs, -np.inf, -const)
        c[Z] = 1.0
        A = A[:r]
        res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integrality,
                   bounds=Bounds(lb, ub), options={"time_limit": time_limit, "mip_rel_gap": 0.005, "disp": False})
        if res.x is None:
            return {"start": start, "end": start, "steps": [], "plan": base_plan, "moves": moves,
                    "status": f"solver: {res.message}"}
        X = res.x
        val = lambda k, pi, di: X[idx[(k, pi, di)]] > 0.5
        adds, drops = [], []
        for pi, pid in enumerate(players):
            if pid in base_adds:
                continue
            for di, sp in enumerate(sps):
                if val("a", pi, di) and pid in cands:
                    adds.append({"id": pid, "from": sp})
                was = (pid in roster) if di == 0 else val("x", pi, di - 1)
                if was and not val("x", pi, di) and not (pid in base_drops and sp >= base_drops[pid]):
                    drops.append({"id": pid, "from": sp})
        plan = self.merge(base_plan, {"adds": adds, "drops": drops})
        # pair each add with a drop on the same day for display
        steps, pool = [], sorted(drops, key=lambda d: d["from"])
        base_exp = self.exp_pts(self.me, sps, base_plan)
        for a in sorted(adds, key=lambda a: a["from"]):
            d = next((d for d in pool if d["from"] == a["from"]), None) or (pool[0] if pool else None)
            if d:
                pool.remove(d)
            steps.append({"add": a["id"], "drop": d["id"] if d else None, "from": a["from"], "gain": np.nan})
        end = self.simulate(w, plan, seed=99) if sims else None
        return {"start": start, "end": end, "steps": steps, "plan": plan, "moves": moves,
                "exp_gain": (self.exp_pts(self.me, sps, plan) - base_exp) * getattr(self, "gain_ratio", 1.0),
                "status": "optimal" if res.success else res.message,
                "lt_cost": float(X[Z])}

    def day_list_ids(self, sp, plan=None):
        ids = self.roster_ids(self.me)
        for a in (plan or {}).get("adds", []):
            if sp >= a["from"] and a["id"] not in ids:
                ids.append(a["id"])
        for d in (plan or {}).get("drops", []):
            if sp >= d["from"]:
                ids = [x for x in ids if x != d["id"]]
        return ids

    # ---------------- backtest support
    def _infer_status(self, p, sp):
        """Injury status as it would have looked on a past date: missed his team's last 3 games = out,
        missed the most recent one = day-to-day."""
        last = sorted(s for s in self.games.get(p["team"], ()) if s < sp)[-3:]
        if not last:
            return "ACTIVE"
        L = p["all_logs"]
        dnp = [s for s in last if s in L and L[s]["min"] == 0]
        if len(dnp) == len(last):
            return "OUT"
        if last[-1] in dnp:
            return "DAY_TO_DAY"
        return "ACTIVE"

    def fetch_news(self, min_proj=24.0, log=print):
        """Download each relevant player's news history once (used by the backtest to know injuries
        as they were reported at the time). Fails quietly: without news the backtest infers injuries
        from missed games only."""
        from concurrent.futures import ThreadPoolExecutor
        url = "https://site.api.espn.com/apis/fantasy/v2/games/fba/news/players"
        ids = [p["id"] for p in self.P.values()
               if max(p["season_avg"] or 0, p["last_avg"] or 0) >= min_proj or p["rostered"]]

        def one(pid):
            try:
                return pid, news_items(self.api.get(f"news_{pid}", url, params={"playerId": pid, "limit": 60}))
            except SystemExit:
                raise
            except Exception:  # noqa: BLE001
                return pid, []
        if self.offline:
            res = [one(i) for i in ids]
        else:
            with ThreadPoolExecutor(8) as ex:
                res = list(ex.map(one, ids))
        self.news = {pid: items for pid, items in res if items}
        log(f"Injury news found for {len(self.news)} of {len(ids)} players.")

    def snapshot(self, sp, rosters, light=False):
        """Rewind the model to the start of scoring period sp: only stats from before that day,
        rosters as they were, no live scores. Injuries come from news published by 6pm ET that day
        when available, otherwise from missed games."""
        self.backtest_mode = True
        self.news_overrides = {}
        self.cur_sp = sp
        for tid, entries in rosters.items():
            if tid in self.teams:
                self.teams[tid]["roster"] = entries
                self.teams[tid]["roster_today"] = entries
                self.teams[tid]["acq"] = {}
        self.pending = {}
        rostered = {e["id"] for es in rosters.values() for e in es}
        archived = load_daily_snapshot(sp, self.cfg["season"], self.cfg["league_id"])
        arch_players = (archived or {}).get("first", {}).get("players", {})
        for p in self.P.values():
            p["logs"] = {s: l for s, l in p["all_logs"].items() if s < sp}
            p.pop("short_out", None)  # the live-news check doesn't apply to replayed days
            p.pop("espn_inj", None)
            # this season's average as of that day (ESPN's season average would include later games)
            got = [l["pts"] for l in p["logs"].values() if l["min"] > 0]
            p["season_avg"] = float(np.mean(got)) if got else None
            p["rostered"] = p["id"] in rostered
            p["fa"] = not p["rostered"]
            p["waivers"] = False
            ap = arch_players.get(str(p["id"]))
            if ap:
                p["inj"] = ap.get("inj") or ap.get("espn_raw") or "ACTIVE"
                if ap.get("espn_raw") and ap.get("espn_raw") != p["inj"]:
                    p["espn_inj"] = ap["espn_raw"]
                if ap.get("short_out"):
                    p["short_out"] = True
                if ap.get("news_override"):
                    self.news_overrides[p["name"]] = dict(ap["news_override"])
            else:
                p["inj"] = self._infer_status(p, sp)
        cutoff = dt.datetime.combine(self.sp_date(sp), dt.time(18, 0), tzinfo=ET)
        self.news_used = {}
        for pid, items in getattr(self, "news", {}).items():
            if str(pid) in arch_players:
                continue  # archived live ESPN snapshot already has true status for this day
            info = injury_from_news(items, cutoff)
            if not info or pid not in self.P:
                continue
            p = self.P[pid]
            played = [g for g, l in p["logs"].items() if l["min"] > 0]
            if played and self.sp_date(max(played)) > info["when"].date():
                continue  # he has played since that news, so it's out of date
            if info["back"] and info["back"] > self.sp_date(sp):
                # known timeline: out until the expected return/re-eval, then gradual ramp
                is_reeval = bool(info.get("reeval"))
                p["espn_inj"] = "OUT"
                p["inj"] = "ACTIVE"
                ov_s = {
                    "back": info["back"].isoformat(), "from_news": True,
                    "p": info.get("p", 0.4 if is_reeval else 0.65),
                    "k_post": info.get("k_post", 3.5 if is_reeval else 2.5),
                    "kind": "reeval" if is_reeval else "timeline",
                    "until": (info["back"] + dt.timedelta(days=21 if is_reeval else 14)).isoformat(),
                }
                if info.get("reeval_date"):
                    ov_s["reeval_date"] = info["reeval_date"].isoformat()
                self.news_overrides[p["name"]] = ov_s
                self.news_used[pid] = (f"re-eval around {info['back'].month}/{info['back'].day}" if is_reeval
                                       else f"out until about {info['back'].month}/{info['back'].day}")
            elif info["status"] in ("OUT", "DAY_TO_DAY"):
                p["inj"] = info["status"]
                self.news_used[pid] = info["status"].lower().replace("_", "-")
            elif info["status"] == "ACTIVE" and p["inj"] != "ACTIVE":
                p["inj"] = "ACTIVE"
                self.news_used[pid] = "returning"
        for p in self.P.values():
            self._build(p)
        self.update_repl()
        self._tm_priors = None
        if not light:
            for p in self.P.values():
                self._teammates(p)
        self.fit_projection_checks(light)
        self._cache = {}
        self._ros_cache = {}

    def realized(self, tid, w, plan=None, daily=None):
        """Points a plan would actually have scored: each day, start the 10 highest-projected
        players who really played (lineups are set knowing who is in), using their real stats.
        daily = {sp: [player ids]} replays the rosters a team really had each day instead."""
        total = 0.0
        for sp in self.week_sps(w):
            ids = daily.get(sp) if daily else None
            lst, slots = self.day_list(tid, sp, plan, ids=ids)
            played = [x for x in lst if sp in self.P[x["id"]]["all_logs"] and self.P[x["id"]]["all_logs"][sp]["min"] > 0]
            total += sum(self.P[x["id"]]["all_logs"][sp]["pts"] for x in played[:self.slots])
        return total

    def realized_proj(self, tid, w, plan=None):
        """Like realized, but each starter who really played counts his projection instead of his real points.
        Separates 'who played' (this vs expected points) from 'how many points' (this vs real points)."""
        total = 0.0
        for sp in self.week_sps(w):
            lst, _ = self.day_list(tid, sp, plan)
            played = [x for x in lst if sp in self.P[x["id"]]["all_logs"] and self.P[x["id"]]["all_logs"][sp]["min"] > 0]
            total += sum(x["m"] for x in played[:self.slots])
        return total

    def pickup_report(self, tid, w, plan, planner):
        """For each pickup in a plan: expected vs real games, and projected vs real points in games played."""
        out = []
        for a in plan.get("adds", []):
            p = self.P[a["id"]]
            gone = min([d["from"] for d in plan.get("drops", []) if d["id"] == a["id"] and d["from"] > a["from"]],
                       default=10 ** 6)
            eg = ag = pp = ap = 0.0
            for sp in self.week_sps(w):
                if sp < a["from"] or sp >= gone or sp not in self.games.get(p["team"], ()):
                    continue
                q, m = self.p_play(p, sp), self.day_mean(p, sp)
                lg = p["all_logs"].get(sp)
                eg += q
                if lg and lg["min"] > 0:
                    ag += 1
                    pp += m
                    ap += lg["pts"]
            out.append({"week": w, "team": self.teams[tid]["name"], "planner": planner, "player": p["name"],
                        "from": self.label(a["from"]), "games_so_far": p["n"],
                        "last_season": p["last_avg"] is not None and p["last_gp"] >= 10,
                        "exp_games": round(eg, 2), "games": ag, "proj_pts_when_played": round(pp, 1),
                        "real_pts_when_played": round(ap, 1)})
        return out

    def actual_result(self, tid, w):
        for m in self.L["schedule"]:
            if m.get("matchupPeriodId") != w:
                continue
            h, a = m.get("home", {}), m.get("away", {})
            if tid in (h.get("teamId"), a.get("teamId")):
                me, op = (h, a) if h.get("teamId") == tid else (a, h)
                return float(me.get("totalPoints") or 0), float(op.get("totalPoints") or 0), op.get("teamId")
        return None

    def move_text(self, r):
        c = self.P[r["add"]]
        when = f"after {self.label(r['from'] - 1)} games" if r["from"] > self.cur_sp else "now"
        drop = f"drop {self.P[r['drop']]['name']}" if r.get("drop") else "into an open spot"
        return f"Add {c['name']} ({c['abbr']}, {c['mean']:.1f} ±{c['sd']:.1f}), {drop} {when}"

    # ---------------- trades
    def stream_slot_curve(self, n_slots=13):
        """Diminishing-returns marginal weekly streaming gain (calibrated pts/wk above a static replacement-level
        hold) for turning the 1st, 2nd, 3rd, ... roster spots into active streaming slots.
        Adapts to the league's weekly add limit, daily starter slots, active roster size, replacement level,
        and calibrated backtest gain_ratio."""
        counts = ((self.L.get("settings") or {}).get("rosterSettings") or {}).get("lineupSlotCounts") or {}
        slots = sum(int(v) for k, v in counts.items() if str(k) not in ("12", "13")) if counts else 10
        ros_sz = sum(int(v) for k, v in counts.items() if str(k) != "13") if counts else int(self.cfg.get("active_roster_size", 13))
        ml = self.move_limit(self.cur_week)
        moves = 10 if ml is None else min(10, max(0, ml))
        cal = float(np.clip(getattr(self, "gain_ratio", 0.78), 0.55, 1.0))
        # Bottom-of-roster players get benched ~15-20% of games on congested slates -> ~2.9 eff starts/wk
        cong = min(1.0, slots / max(float(slots), ros_sz - 1.0))
        eff_starts = 3.45 * cong
        # Total extra active games/wk achievable across all churn slots (capped by weekly moves & open daily slots)
        open_cap = max(0.0, 7.0 * slots - ros_sz * eff_starts) * 0.45
        extra_g_tot = min(moves * 0.95, open_cap) if moves > 0 else 0.0
        decay = 0.60
        raw_w = [decay ** j for j in range(n_slots)]
        w_sum = sum(raw_w) or 1.0
        stream_ppg = max(15.0, float(self.repl) - 0.3)
        deltas = [extra_g_tot * (w / w_sum) * stream_ppg * cal for w in raw_w]
        return deltas, eff_starts

    def stream_adjusted_values(self, tid=None):
        """Roster-aware Hold-vs-Stream valuation for every player in M.P from `tid`'s perspective.
        Ranks `tid`'s active roster weakest-to-strongest so slot #13 competes against Churn Slot #1,
        #12 against Churn Slot #2, #11 against Churn Slot #3, etc. Accounts for rival-pickup cost
        (dropping a positive-VOR player helps a playoff rival) and diminishing returns of extra churn slots.
        Returns dict: {pid: (stream_bar_ppg, hold_vs_stream_wk, churn_rank_or_None)}, plus k_churn."""
        tid = self.me if tid is None else tid
        active = self.roster_ids(tid)
        deltas, eff_starts = self.stream_slot_curve(max(13, len(active) + 3))
        ranked = sorted(active, key=self.ros)  # weakest first -> index 0 = 1st churn slot
        out = {}
        k_churn = 0
        for idx, pid in enumerate(ranked):
            ds = deltas[idx] if idx < len(deltas) else 0.0
            ros = self.ros(pid)
            bar = float(self.repl) + ds / max(1.0, 2.0 * eff_starts)
            hvs = (2.0 * eff_starts * ros - ds) if ros >= 0.0 else (eff_starts * ros - ds)
            if hvs < 0.0:
                k_churn += 1
            out[pid] = (bar, hvs, idx + 1)
        # Non-active / FA / rival players are judged against the team's next marginal streaming slot
        ref_idx = min(len(deltas) - 1, max(0, k_churn - 1)) if k_churn > 0 else 0
        ds_ref = deltas[ref_idx]
        bar_ref = float(self.repl) + ds_ref / max(1.0, 2.0 * eff_starts)
        for pid in self.P:
            if pid not in out:
                ros = self.ros(pid)
                hvs = (2.0 * eff_starts * ros - ds_ref) if ros >= 0.0 else (eff_starts * ros - ds_ref)
                out[pid] = (bar_ref, hvs, None)
        return out, k_churn

    def open_spot_value(self, after_active, open_n, avg_g):
        """Diminishing-returns value of `open_n` newly opened roster spots in a trade, conditioned on how many
        streaming/churn slots `after_active` already has."""
        if open_n <= 0:
            return 0.0
        deltas, eff_starts = self.stream_slot_curve(max(13, len(after_active) + open_n + 2))
        ranked = sorted(after_active, key=self.ros)
        k0 = 0
        for idx, pid in enumerate(ranked):
            ds = deltas[idx] if idx < len(deltas) else 0.0
            ros = self.ros(pid)
            hvs = (2.0 * eff_starts * ros - ds) if ros >= 0.0 else (eff_starts * ros - ds)
            if hvs < 0.0:
                k0 += 1
        # Convert marginal weekly streaming gain of slots (k0+1 .. k0+open_n) to conservative ROS per-game rate
        # (discounted ~2.5-3 effective weeks of net streaming edge before natural churn/injuries open a slot anyway)
        base_floor = 0.4 * max(1.0, self.fa_bar())
        tot = 0.0
        for j in range(open_n):
            idx = k0 + j
            ds = deltas[idx] if idx < len(deltas) else 0.0
            rate_pg = max(base_floor, ds / max(1.0, eff_starts * 8.0))
            tot += rate_pg * avg_g
        return tot

    def trade(self, give, get, playoff_weight=1.5):
        """Evaluate a trade using day-by-day teammate-adjusted ROS value (player_ros_profile),
        injury-exit/rust-cleaned long-term baselines, forced drops or diminishing-returns open-spot value,
        actual 10-slot playoff lineup fit, team-stacking/role-shift warnings, confidence band, and veto check."""
        G, R = [self.find(x) for x in give], [self.find(x) for x in get]
        po = sorted(self.playoff_sps())
        po_set = set(po)

        prof = lambda i: self.player_ros_profile(i, playoff_weight=playoff_weight)
        val = lambda i: prof(i)["value"]
        avg_g = float(np.mean([prof(i)["wgames"] for i in G + R])) if (G + R) else 1.0
        counts = ((self.L.get("settings") or {}).get("rosterSettings") or {}).get("lineupSlotCounts") or {}
        cap = sum(int(v) for k, v in counts.items() if str(k) != "13") if counts else int(self.cfg.get("active_roster_size", 13))
        my_active = self.roster_ids(self.me)
        cap_t = max(cap, len(my_active))
        # Account for actual forced drops when receiving more players, or open spots when consolidating
        after_active = [i for i in my_active if i not in G] + [i for i in R if i not in my_active]
        excess = len(after_active) - cap_t
        drops, spot_val, open_n = [], 0.0, 0
        if excess > 0:
            drops = sorted(after_active, key=val)[:excess]
        elif len(G) > len(R):
            open_n = len(G) - len(R) if excess == 0 else -excess
            spot_val = self.open_spot_value(after_active, open_n, avg_g)
        post_roster = [i for i in after_active if i not in drops]
        drop_val = sum(val(i) for i in drops)
        net = sum(map(val, R)) - sum(map(val, G)) - drop_val + spot_val
        near_net = sum(prof(i)["near_val"] for i in R) - sum(prof(i)["near_val"] for i in G) - sum(prof(i)["near_val"] for i in drops)
        po_net = sum(prof(i)["po_val"] for i in R) - sum(prof(i)["po_val"] for i in G) - sum(prof(i)["po_val"] for i in drops)

        # Actual 10-slot playoff lineup fit (before vs after across all playoff game days)
        playoff_fit_delta = None
        if po:
            def po_roster_pts(ids, filler_n=0):
                tot = 0.0
                for sp in po:
                    lst = []
                    for pid in ids:
                        p_ = self.P.get(pid)
                        if p_ and sp in self.games.get(p_["team"], ()):
                            lst.append((self.p_play(p_, sp, raw=True), self.day_mean(p_, sp, ros=True)))
                    # Fill open roster spot(s) with static replacement-level player(s) (~50% of playoff days)
                    for _ in range(filler_n):
                        lst.append((0.50, float(self.repl)))
                    if lst:
                        lst.sort(key=lambda x: -x[1])
                        tot += poisson_binomial_topk([x[0] for x in lst], [x[1] for x in lst], self.slots)[0]
                return tot
            po_spot = (self.open_spot_value(after_active, open_n, len(po) * 0.5) if open_n > 0 else 0.0)
            playoff_fit_delta = po_roster_pts(post_roster, filler_n=open_n) - po_roster_pts(my_active) + po_spot

        # Estimation uncertainty band (p25 / expected / p75)
        var_net = 0.0
        for i in G + R + drops:
            pr = prof(i)
            se_i = float(self.P[i].get("mean_se", 2.0))
            if pr["traded_games"] is not None and pr["traded_games"] < 10:
                se_i += 1.5
            sig = se_i * pr["exp_wgames"]
            var_net += sig * sig
        net_sd = float(np.sqrt(var_net))
        p25, p75 = net - 0.6745 * net_sd, net + 0.6745 * net_sd

        # Actionable warnings: role-shift inflation, injury-rust sell-low, NBA team stacking, recent trade
        warnings = []
        for side, lst in (("give", G), ("get", R)):
            for i in lst:
                p_, pr = self.P[i], prof(i)
                nm = p_["name"]
                if pr["proj_near"] - pr["proj_playoff"] >= 1.5:
                    tag = "Buy-high alert" if side == "get" else "Sell-high note"
                    warnings.append(
                        f"{tag} — {nm}: short-term {pr['proj_near']:.1f} (next 3w) drops to "
                        f"{pr['proj_playoff']:.1f} once injured teammates return.")
                if pr["proj_ros"] - pr["proj_now"] >= 1.5:
                    tag = "Sell-low alert" if side == "give" else "Buy-low note"
                    warnings.append(
                        f"{tag} — {nm}: current {pr['proj_now']:.1f} is depressed by injury exit/return rust "
                        f"(healthy ROS baseline {pr['proj_ros']:.1f}).")
                if pr["traded_games"] is not None and pr["traded_games"] < 10:
                    warnings.append(
                        f"Recent NBA trade — {nm}: only {pr['traded_games']}g with {p_['abbr']} (elevated role uncertainty).")
        by_nba = {}
        for i in post_roster:
            p_ = self.P.get(i)
            if p_:
                by_nba.setdefault(p_["team"], []).append(p_["name"])
        added_teams = {self.P[i]["team"] for i in R}
        for tid_, names in by_nba.items():
            if tid_ in added_teams and len(names) >= 3:
                warnings.append(
                    f"{len(names)}-player {self.abbr.get(tid_, tid_)} stack ({', '.join(names)}) — "
                    f"correlated blowout/rest risk and shared usage.")

        # League veto / perceived fairness check (season-avg excess above replacement)
        perc_give, perc_get = self.perceived_ros_excess(G), self.perceived_ros_excess(R)
        if len(G) > len(R):
            veto_ok = perc_give >= perc_get
            veto_check = (f"Likely passes 2-for-1 fairness (perceived season excess: give {perc_give:.0f} vs get {perc_get:.0f})"
                          if veto_ok else
                          f"Veto risk on 2-for-1 (perceived season excess: give {perc_give:.0f} < get {perc_get:.0f})")
        elif len(R) > len(G):
            veto_ok = perc_get >= perc_give
            veto_check = (f"Likely passes 1-for-2 fairness (perceived season excess: get {perc_get:.0f} vs give {perc_give:.0f})"
                          if veto_ok else
                          f"Veto risk on 1-for-2 (perceived season excess: get {perc_get:.0f} < give {perc_give:.0f})")
        else:
            diff_p = perc_get - perc_give
            veto_ok = abs(diff_p) <= max(80.0, 0.25 * max(perc_give, perc_get, 1.0))
            veto_check = f"Perceived season excess: give {perc_give:.0f} vs get {perc_get:.0f} ({diff_p:+.0f})"

        pg = lambda ids: sum(sum(1 for x in self.games.get(self.P[i]["team"], ()) if x in po_set) for i in ids)
        def mk_row(side, i):
            pr = prof(i)
            return {
                "side": side, "player": self.P[i]["name"],
                "proj": round(pr["proj_now"], 1),
                "ros_proj": round(pr["proj_ros"], 1),
                "near_3w": round(pr["proj_near"], 1),
                "playoff_proj": round(pr["proj_playoff"], 1),
                "plays_pct": round(pr["plays_pct"] * 100),
                "games_left": pr["games_left"],
                "playoff_games": pr["playoff_games"],
                "value": round(pr["value"]),
            }
        rows = [mk_row(side, i) for side, lst in (("give", G), ("get", R)) for i in lst]
        for i in drops:
            rows.append(mk_row("forced_drop", i))
        return {"rows": rows, "spot_value": spot_val, "drop_value": drop_val,
                "drops": [self.P[i]["name"] for i in drops], "playoff_weight": playoff_weight,
                "playoff_games_change": pg(R) - pg(G) if po_set else None,
                "playoff_fit_delta": playoff_fit_delta,
                "near_net": near_net, "po_net": po_net,
                "net": net, "per_game": net / max(1.0, avg_g),
                "net_sd": net_sd, "p25": p25, "p75": p75,
                "warnings": warnings, "veto_check": veto_check, "veto_ok": veto_ok,
                "perceived_give": perc_give, "perceived_get": perc_get}

    # ---------------- lookup and tables
    def find(self, name):
        if isinstance(name, int):
            return name
        low = name.lower()
        m = [p for p in self.P.values() if low in p["name"].lower()]
        if not m:
            raise SystemExit(f"No player matching '{name}'")
        m.sort(key=lambda p: (not p["rostered"], -p["mean"]))
        return m[0]["id"]

    def players_table(self):
        rows = []
        next7 = [self.cur_sp + i for i in range(7)]
        sav, _ = self.stream_adjusted_values(self.me)
        for p in self.P.values():
            g7 = [s for s in next7 if s in self.games.get(p["team"], ())]
            sa = p["season_avg"] if (p["season_avg"] is not None and p["n"] > 0) else None
            pr = self.player_ros_profile(p["id"])
            ros = pr["ros_per_game"]
            av = pr["plays_pct"]
            s_vor = (sa - self.repl) * av if sa is not None else None
            s_bar, hvs, _ = sav[p["id"]]
            rows.append({
                "player": p["name"], "nba_team": p["abbr"],
                "fantasy_team": self.teams[p["owner"]]["name"] if p["owner"] else ("Waivers" if p["waivers"] else "Free agent"),
                "status": self.display_status(p), "projection": round(p["mean"], 1),
                "ros_projection": round(pr["proj_ros"], 1),
                "playoff_projection": round(pr["proj_playoff"], 1),
                "season_avg": round(sa, 1) if sa is not None else None,
                "proj_vs_season": round(p["mean"] - sa, 1) if sa is not None else None,
                "sd": round(p["sd"], 1),
                "mean_se": round(p.get("mean_se", 0.0), 1),
                "floor_p10": round(max(0, p["mean"] - 1.2816 * p.get("pred_sd", p["sd"])), 1),
                "ceiling_p90": round(p["mean"] + 1.2816 * p.get("pred_sd", p["sd"]), 1),
                "recent_weighted": round(p["recent"], 1),
                "shooting_luck_adj": round(p.get("shot_adj", 0.0), 1),
                "last_season_avg": round(p["last_avg"], 1) if p["last_avg"] is not None and p["last_gp"] >= 10 else None,
                "last_season_adj": round(p["last_adj"], 1) if p.get("last_adj") is not None else None,
                "age": p.get("age"),
                "games_played": p["n"], "missed_rate_pct": round(p["miss_rate"] * 100),
                "value_above_repl_per_game": round(ros, 2),
                "season_vor_per_game": round(s_vor, 2) if s_vor is not None else None,
                "vor_vs_season": round(ros - s_vor, 2) if s_vor is not None else None,
                "stream_bar_ppg": round(s_bar, 1),
                "hold_vs_stream_wk": round(hvs, 1),
                "games_next_7_days": len(g7),
                "exp_pts_next_7_days": round(sum(self.p_play(p, s) * self.day_mean(p, s) for s in g7), 1),
                "teammate_effects": "; ".join(self.teammate_text(p, t, g7) for t in p["tm"]
                                              if t["n_without"] >= 3 or self.p_play(self.P[t["q"]], g7[0] if g7 else self.cur_sp) <= TM_PRIOR_MIN_P),
                "proj_next_game": round(next((self.day_mean(p, s) for s in g7), p["mean"]), 1),
                "last_10_games": ", ".join(str(x) for x in p["last10"]),
            })
        return pd.DataFrame(rows).sort_values("projection", ascending=False)

    def teammate_text(self, p, t, days):
        """'If RJ Barrett sits: +3.2 pts ... (he's ACTIVE, plays 94% next game, so +0.2 applied)'."""
        q = self.P[t["q"]]
        nxt = next((s_ for s_ in days if s_ in self.games.get(q["team"], ())), None)
        pq = self.p_play(q, nxt) if nxt is not None else 1 - min(0.25, 0.6 * q["miss_rate"])
        applied = 0.0 if (t["n_without"] < 3 and pq > TM_PRIOR_MIN_P) else t["delta"] * ((1 - pq) - t["frac_wo"])
        tag = f"{t['n_without']} g without him" if t["n_without"] >= 3 else f"prior + {t['n_without']} g without him"
        return (f"If {t['name']} sits: {t['delta']:+.1f} pts, {t['dmin']:+.1f} min ({tag}). "
                f"Now {self.display_status(q)}, plays {pq * 100:.0f}% next game, so {applied:+.1f} applied")

    def streamer_table(self, w):
        sps = self.rem_sps(w)
        rows = []
        for p in self.P.values():
            if not p["fa"]:
                continue
            g = [s for s in sps if s in self.games.get(p["team"], ())]
            if not g:
                continue
            rows.append({"player": p["name"], "nba_team": p["abbr"], "status": self.display_status(p),
                         "waivers": p["waivers"], "projection": round(p["mean"], 1), "sd": round(p["sd"], 1),
                         "mean_se": round(p.get("mean_se", 0.0), 1),
                         "ceiling_p90": round(p["mean"] + 1.2816 * p.get("pred_sd", p["sd"]), 1),
                         "floor_p10": round(max(0, p["mean"] - 1.2816 * p.get("pred_sd", p["sd"])), 1),
                         "games_left_this_week": len(g), "days": " ".join(self.label(s) for s in g),
                         "raw_exp_pts_this_week": round(sum(self.p_play(p, s) * self.day_mean(p, s) for s in g), 1),
                         "value_above_repl_per_game": round(self.ros(p["id"]), 2)})
        return pd.DataFrame(rows).sort_values("raw_exp_pts_this_week", ascending=False)


# ----------------------------------------------------------------------------- outputs
def find_browser_cookies():
    """Look for ESPN login cookies saved by Firefox on this computer (Firefox keeps them unencrypted).
    Returns the most recently used espn_s2 and SWID, or None."""
    homes = [os.path.expanduser("~/Library/Application Support/Firefox/Profiles"),
             os.path.expanduser("~/.mozilla/firefox"),
             os.path.join(os.environ.get("APPDATA", ""), "Mozilla", "Firefox", "Profiles")]
    best = {}
    for home in homes:
        for db in glob.glob(os.path.join(home, "*", "cookies.sqlite")):
            tmpdir = tempfile.mkdtemp()
            try:
                for suffix in ("", "-wal", "-shm"):
                    if os.path.exists(db + suffix):
                        shutil.copy2(db + suffix, os.path.join(tmpdir, "c.sqlite" + suffix))
                con = sqlite3.connect(os.path.join(tmpdir, "c.sqlite"))
                rows = con.execute("SELECT name, value, lastAccessed FROM moz_cookies "
                                   "WHERE host LIKE '%espn.com' AND name IN ('espn_s2', 'SWID')").fetchall()
                con.close()
            except Exception:
                rows = []
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
            for name, value, last in rows:
                if name not in best or last > best[name][1]:
                    best[name] = (value, last)
    if "espn_s2" in best and "SWID" in best:
        return {"espn_s2": best["espn_s2"][0], "swid": best["SWID"][0], "browser": "Firefox"}
    return None


def setup(cfg_path):
    """Guided setup: find or ask for the ESPN login, test it, pick your team, save config.json."""
    import requests
    raw = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            raw = json.load(f)
    elif os.path.exists(os.path.join(HERE, "config.example.json")):
        with open(os.path.join(HERE, "config.example.json")) as f:
            raw = json.load(f)
    cfg = dict(DEFAULT_CONFIG, **raw)
    print("\n=== Fantasy model setup ===")
    s2 = swid = None
    found = find_browser_cookies()
    if found:
        ans = input(f"Found your ESPN login in {found['browser']}. Use it? [Y/n] ").strip().lower()
        if ans in ("", "y", "yes"):
            s2, swid = found["espn_s2"], found["swid"]
    if not s2:
        print("\nSign in at fantasy.espn.com, then copy two cookies from your browser's developer tools")
        print("(Firefox: Storage > Cookies > https://www.espn.com; Chrome: Application > Cookies).")
        s2 = input("Paste espn_s2: ").strip().strip('"')
        swid = input("Paste SWID: ").strip()
    swid = "{" + swid.strip().strip('"').strip("{}") + "}"
    lid = input(f"League ID [{cfg['league_id']}]: ").strip() or cfg["league_id"]
    season = input(f"Season [{cfg['season']}]: ").strip() or cfg["season"]
    url = (f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{season}"
           f"/segments/0/leagues/{lid}")
    r = requests.get(url, params={"view": "mTeam"}, cookies={"espn_s2": s2, "SWID": swid}, timeout=30)
    if r.status_code != 200:
        sys.exit(f"ESPN said {r.status_code}. Check that you're signed in, then run setup again.")
    teams = r.json().get("teams", [])
    print("\nTeams in this league:")
    for t in teams:
        rec = t.get("record", {}).get("overall", {})
        print(f"  {t['id']}: {t.get('name', '?')} ({rec.get('wins', 0)}-{rec.get('losses', 0)})")
    tid = input(f"Your team number [{cfg['team_id']}]: ").strip() or cfg["team_id"]
    tname = next((t.get("name", "") for t in teams if str(t["id"]) == str(tid)), "")
    raw.update({"league_id": int(lid), "season": int(season), "team_id": int(tid), "team_name": tname,
                "espn_s2": s2, "swid": swid})
    with open(cfg_path, "w") as f:
        json.dump(raw, f, indent=2)
    print(f"\nSaved to {cfg_path}. It holds your ESPN login, so don't share it.")


def realistic_plan(steps, tid, day_team, waiver_days):
    """Replay a plan's moves the way they'd really have gone: a pickup fails if another team owned the
    player that day, or if he was dropped within the waiver period. The drop paired with a failed pickup
    is cancelled, and a later move that would have dropped the missing player drops the one who kept
    the spot instead. Returns the plan and how many pickups failed."""
    def owners(sp_):
        return day_team.get(sp_)
    def taken(pid, f):
        o = owners(f)
        if o and any(pid in ids for t, ids in o.items() if t != tid):
            return True
        for d in range(f - waiver_days + 1, f + 1):
            a, b = owners(d - 1), owners(d)
            if a and b and any(pid in ids for ids in a.values()) and not any(pid in ids for ids in b.values()):
                return True
        return False
    kept, holder, failed = [], {}, 0
    for st in sorted(steps, key=lambda r: r["from"]):
        a, d, f = st["add"], st.get("drop"), st["from"]
        while d in holder:
            d = holder[d]
        if taken(a, f):
            failed += 1
            if d is not None:
                holder[a] = d
            continue
        kept.append({"add": a, "drop": d, "from": f})
    plan = {"adds": [{"id": k["add"], "from": k["from"]} for k in kept],
            "drops": [{"id": k["drop"], "from": k["from"]} for k in kept if k["drop"] is not None]}
    return plan, failed, len(kept)


def mark_waivers(bt, sp, day_team, waiver_days):
    """Free agents dropped by anyone within the waiver period before day sp can't be picked up yet."""
    for d in range(sp - waiver_days + 1, sp + 1):
        a, b = day_team.get(d - 1), day_team.get(d)
        if a and b:
            for pid in set().union(*a.values()) - set().union(*b.values()):
                if pid in bt.P and bt.P[pid]["fa"]:
                    bt.P[pid]["waivers"] = True


def replay_daily(bt, tid, w, day_team, waiver_days):
    """Daily re-planning: every morning, rewind to what was known that day (stats, injury news, who
    owned whom at the end of the previous day, this team's roster after the moves already made),
    solve the integer program for the rest of the week, and make only the moves for today's games.
    Returns the moves made, in the planners' step format."""
    sps = bt.week_sps(w)
    start = {e["id"]: e for e in bt.history[w][tid]}
    made, roster, dropped = [], dict(start), set()
    for d in sps:
        prev = bt.history[w] if d == sps[0] else bt.history_daily[w].get(d - 1, bt.history[w])
        rosters = {t: es for t, es in prev.items() if t != tid}
        rosters[tid] = list(roster.values())
        bt.snapshot(d, rosters)
        mark_waivers(bt, d - 1, day_team, waiver_days)  # only drops already known by this morning
        for pid in dropped:  # players this team dropped earlier this week are on waivers
            if pid in bt.P:
                bt.P[pid]["waivers"] = True
        bt.me = tid
        bt.teams[tid]["acq"] = {str(w): len(made)}
        res = bt.plan_milp(w, sims=False)
        for st in res["steps"]:
            if st["from"] != d:
                continue  # later moves get reconsidered tomorrow
            made.append({"add": st["add"], "drop": st.get("drop"), "from": d})
            if st.get("drop") in roster:
                del roster[st["drop"]]
                dropped.add(st["drop"])
            roster[st["add"]] = {"id": st["add"], "slot": 12}
    return made


ACC_H = [3, 4, 6, 8, 10, 12, 16, 24, None]   # None = all games this season weighted equally
ACC_K = [0, 1, 2, 3, 5, 8, 12, 20, 30, 45]


def projection_accuracy(M, grid_h=ACC_H, grid_k=ACC_K, min_proj=25.0):
    """How well projections made before each game matched what the player scored, for every game this
    season with at least one earlier game. Uses the same formula as the model (recency half-life H,
    prior weight k, prior = last season and this season to date) with only earlier games.
    Scores every (H, k) pair; 'relevant' games are those where the current settings projected >= min_proj."""
    cur_h, cur_k = M.cfg["recency_half_life_games"], M.cfg["prior_weight_games"]
    hs = list(dict.fromkeys(list(grid_h) + [cur_h]))
    ks = list(dict.fromkeys(list(grid_k) + [cur_k]))
    obs = {(h, k): [] for h in hs for k in ks}
    base = {"Season average so far": [], "Last 5 games": [], "Last season's average": []}
    actual, player_of, cover = [], [], []
    a_test = float(M.cfg.get("shooting_regression", 0.75) or 0.0) or 0.75
    VARS = [("None (raw points, last season as is)", 0.0, False), ("Shooting luck only", a_test, False),
            ("Age only", 0.0, True), ("Shooting luck + age", a_test, True)]
    vpred, fut10 = {v[0]: [] for v in VARS}, []

    def proj_with(hist, la, lgp, h, k, mins=None):
        return bayes_projection(hist, h, k, la, lgp, k_new=getattr(M, "shrink_k", 0), repl=M.repl, mins=mins)[0]

    for p in M.P.values():
        lg = sorted((s_, l) for s_, l in p["all_logs"].items() if l["min"] > 0)
        if len(lg) < 2:
            continue
        pts_raw = np.array([l["pts"] for _, l in lg], dtype=float)
        mins_raw = np.array([l["min"] for _, l in lg], dtype=float)
        S = np.array([l.get("sh", (0,) * 6) for _, l in lg], dtype=float)
        has_last = p["last_avg"] is not None and p["last_gp"] >= 10
        lgp = p["last_gp"] if has_last else 0
        k0 = getattr(M, "shrink_k", 0)
        for j in range(1, len(pts_raw)):
            hist, la = adjusted_inputs(M, p, S, pts_raw, j)
            m_hist = mins_raw[:j] if j >= 3 else None
            for name, al, ag in VARS:
                hv, lv = adjusted_inputs(M, p, S, pts_raw, j, alpha=al, age_on=ag)
                vpred[name].append(proj_with(hv, lv if has_last else None, lgp, cur_h, cur_k, mins=m_hist))
            fut10.append(float(pts_raw[j:j + 10].mean()) if len(pts_raw) - j >= 5 else np.nan)
            pts = pts_raw
            for h in hs:
                for k in ks:
                    obs[(h, k)].append(proj_with(hist, la if has_last else None, lgp, h, k, mins=m_hist))
                if h == cur_h:  # the model's predictive spread (game SD + mean uncertainty), for the interval check
                    w = np.ones(j) if h is None else _wts(j, h)
                    W = float(w.sum())
                    weff = float(W * W / (w * w).sum())
                    hr = pts_raw[:j]
                    v = float((w * (hr - float((w * hr).sum() / W)) ** 2).sum() / W)
                    mu = obs[(cur_h, cur_k)][-1]
                    psd = 0.3 * mu + 4
                    sd = np.sqrt((weff * v * (j / (j - 1) if j > 1 else 1) + 6 * psd ** 2) / (weff + 6))
                    k_cur = effective_prior_games(cur_k, lgp, has_last, k0)
                    n_info = j + (k_cur if has_last else max(float(k0), 3.0))
                    pred_sd = np.sqrt(sd ** 2 + (sd ** 2) / max(1.0, n_info))
                    cover.append(abs(pts[j] - mu) <= 1.2816 * pred_sd)
            base["Season average so far"].append(pts_raw[:j].mean())
            base["Last 5 games"].append(pts_raw[:j][-5:].mean())
            base["Last season's average"].append(p["last_avg"] if has_last else pts_raw[:j].mean())
            actual.append(pts[j])
            player_of.append(p["id"])
    if not actual:
        return None
    y, pid = np.array(actual), np.array(player_of)
    cur = np.array(obs[(cur_h, cur_k)])
    rel = cur >= min_proj

    def stats(pred, mask):
        e = y[mask] - pred[mask]
        return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean())}

    def cluster_t(pa, pb, mask):
        """Paired test of squared errors, averaged per player first (a player's games aren't independent)."""
        d = (y - pa) ** 2 - (y - pb) ** 2
        per = pd.Series(d[mask]).groupby(pid[mask]).mean()
        return float(per.mean() / (per.std(ddof=1) / np.sqrt(len(per)))) if len(per) > 2 and per.std() > 0 else 0.0

    rows = []
    for (h, k), pred in obs.items():
        pred = np.array(pred)
        a, r = stats(pred, np.ones(len(y), bool)), stats(pred, rel)
        rows.append({"half_life_games": "all equal" if h is None else h, "prior_weight_games": k,
                     "rmse_relevant": round(r["rmse"], 2), "mae_relevant": round(r["mae"], 2),
                     "bias_relevant": round(r["bias"], 2), "rmse_all": round(a["rmse"], 2),
                     "current": "yes" if (h, k) == (cur_h, cur_k) else "", "_hi": hs.index(h), "_k": k})
    grid = pd.DataFrame(rows).sort_values("rmse_relevant").reset_index(drop=True)
    best = grid.iloc[0]
    best_h, best_k = hs[int(best["_hi"])], int(best["_k"])
    best_pred = np.array(obs[(best_h, best_k)])
    t = cluster_t(cur, best_pred, rel)
    cur_row = grid[grid["current"] == "yes"].iloc[0]
    gain = float(cur_row["rmse_relevant"] - best["rmse_relevant"])
    bl = []
    for name, pred in list(base.items()) + [("Model, current settings", cur), ("Model, best settings", best_pred)]:
        r = stats(np.array(pred), rel)
        bl.append({"projection": name, "rmse_relevant": round(r["rmse"], 2), "mae_relevant": round(r["mae"], 2),
                   "bias_relevant": round(r["bias"], 2)})
    grid["_hs"] = grid["_hi"].map(lambda i: 1e9 if hs[int(i)] is None else hs[int(i)])
    heat = grid.pivot_table(index="_hs", columns="prior_weight_games", values="rmse_relevant").sort_index()
    heat.index = ["all equal" if h >= 1e9 else str(int(h)) for h in heat.index]
    heat.index.name = "half-life (games)"
    grid = grid.drop(columns=["_hs"])
    # what each adjustment does, judged on the next game and on the average of the next 10 (true level)
    f10 = np.array(fut10)
    m10 = rel & ~np.isnan(f10)
    v0 = np.array(vpred[VARS[0][0]])
    adj_rows = []
    for name, _, _ in VARS:
        pr = np.array(vpred[name])
        e1, e10 = y[rel] - pr[rel], f10[m10] - pr[m10]
        d = (f10 - pr) ** 2 - (f10 - v0) ** 2
        per = pd.Series(d[m10]).groupby(pid[m10]).mean()
        tt = float(per.mean() / (per.std(ddof=1) / np.sqrt(len(per)))) if len(per) > 2 and per.std() > 0 else 0.0
        adj_rows.append({"projection": name, "rmse_next_game": round(float(np.sqrt((e1 ** 2).mean())), 3),
                         "rmse_next_10_avg": round(float(np.sqrt((e10 ** 2).mean())), 3) if len(e10) else None,
                         "bias_next_10_avg": round(float(e10.mean()), 2) if len(e10) else None,
                         "t_vs_none": round(tt, 2) if name != VARS[0][0] else None})
    return {"grid": grid.drop(columns=["_hi", "_k"]), "heat": heat, "baselines": pd.DataFrame(bl),
            "adjust": pd.DataFrame(adj_rows), "n10": int(m10.sum()),
            "n_all": int(len(y)), "n_rel": int(rel.sum()), "n_players": int(len(set(pid[rel]))),
            "coverage80": float(np.mean(np.array(cover)[rel])) if cover else None,
            "current": (cur_h, cur_k), "best": (best_h, best_k), "gain": gain, "t": t,
            "edge": best_k == max(ks) or (best_h is not None and best_h == min(h for h in hs if h is not None)),
            "recommend": gain >= 0.05 and t >= 2.0, "min_proj": min_proj}


def injury_table(M, min_proj=25.0):
    """Every injured or sidelined player the model knows about (rostered, or projected >= min_proj),
    with how the model is treating the injury and what it expects next."""
    rows = []
    for p in M.P.values():
        o = M.get_override(p["name"])
        o_on = bool(o) and not (o.get("until") and M.cur_sp > M.date_to_sp(o["until"]))
        hurt = p["inj"] not in ("ACTIVE", "NORMAL", None) or o_on or p.get("out_streak", 0) >= 2
        if not hurt or not (p["rostered"] or p["mean"] >= min_proj or o_on):
            continue
        news = getattr(M, "fresh_outs", {}).get(p["id"], "")
        if o_on and o.get("from_news"):
            how = news or "return date from the news"
        elif o_on:
            bits = [f"back {o['back']}" if o.get("back") else "", f"plays {o['p']:.0%}" if o.get("p") is not None else "",
                    f"until {o['until']}" if o.get("until") else ""]
            how = "your injury note: " + ", ".join(b for b in bits if b)
        elif p.get("short_out"):
            how = "just ruled out, no timeline in the news: treated as day to day"
        elif p["inj"] in ("OUT", "INJURY_RESERVE"):
            how = ("out: odds he's back rise with each game, more slowly the longer he's been out"
                   + (" (injured reserve: slower still)" if p["inj"] == "INJURY_RESERVE" else ""))
        elif p["inj"] in ("DAY_TO_DAY", "QUESTIONABLE", "DOUBTFUL"):
            how = p["inj"].lower().replace("_", " ")
        elif p.get("out_streak", 0) >= 2:
            how = "no injury tag but missing recent games (treated as healthy)"
        else:
            how = p["inj"].lower()
        upcoming = sorted(g for g in M.games.get(p["team"], ()) if g >= M.cur_sp)
        nxt = upcoming[0] if upcoming else None
        wk = [g for g in upcoming if g < M.cur_sp + 7]
        owner = M.teams[p["owner"]]["name"] if p["owner"] in M.teams else ("waivers" if p.get("waivers") else "free agent")
        rows.append({"player": p["name"], "fantasy_team": owner, "nba_team": p["abbr"],
                     "espn_status": p.get("espn_inj", p["inj"]), "games_missed_in_a_row": p.get("out_streak", 0),
                     "how_the_model_treats_it": how,
                     "next_game": M.label(nxt) if nxt else "",
                     "chance_plays_next_game_pct": round(100 * M.p_play(p, nxt)) if nxt else None,
                     "exp_games_next_7_days": f"{sum(M.p_play(p, g) for g in wk):.1f} of {len(wk)}",
                     "exp_games_missed_now": round(M.expected_missed_now(p["id"]), 1),
                     "missed_pct_season": round(100 * p["miss_rate"]),
                     "latest_injury_news": getattr(M, "news_info", {}).get(p["id"], ""),
                     "projection_when_playing": round(p["mean"], 1),
                     "value_above_repl_per_game": round(M.ros(p["id"]), 2),
                     "_mine": p["owner"] == M.me})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values(["_mine", "projection_when_playing"], ascending=[False, False])
    return df.drop(columns=["_mine"]).reset_index(drop=True)


def league_scoring_map(settings):
    """Map ESPN statId strings to fantasy points per unit from league scoringSettings."""
    items = ((settings or {}).get("scoringSettings") or {}).get("scoringItems") or []
    if not items:
        return {"0": 1.0, "1": 4.0, "2": 4.0, "3": 2.0, "6": 1.0, "11": -2.0,
                "13": 2.0, "14": -1.0, "15": 1.0, "16": -1.0, "17": 1.0}
    return {str(i.get("statId")): float(i.get("points", 0.0)) for i in items}


def _parse_made_att(s):
    try:
        a, b = str(s).split("-")
        return float(a), float(b)
    except (ValueError, AttributeError):
        return 0.0, 0.0


def score_espn_gamelog_row(names, stats, scoring):
    """Parse one ESPN public athlete gamelog row into (fantasy_pts, minutes, shot_tuple)."""
    by_name = dict(zip(names, stats))
    try:
        mins = float(by_name.get("minutes", 0) or 0)
    except ValueError:
        mins = 0.0
    if mins <= 0:
        return None
    fgm, fga = _parse_made_att(by_name.get("fieldGoalsMade-fieldGoalsAttempted"))
    tpm, tpa = _parse_made_att(by_name.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
    ftm, fta = _parse_made_att(by_name.get("freeThrowsMade-freeThrowsAttempted"))
    val = lambda k: float(by_name.get(k, 0) or 0) if str(by_name.get(k, "")).replace(".", "", 1).lstrip("-").isdigit() else 0.0
    pts_s, reb, ast, blk, stl, tov, fls = (val("points"), val("totalRebounds"), val("assists"),
                                          val("blocks"), val("steals"), val("turnovers"), val("fouls"))
    st_map = {"0": pts_s, "1": blk, "2": stl, "3": ast, "6": reb, "11": tov,
              "13": fgm, "14": fga, "15": ftm, "16": fta, "17": tpm, "18": tpa, "19": fls}
    fpts = sum(scoring.get(k, 0.0) * v for k, v in st_map.items())
    return {"pts": round(float(fpts), 2), "min": mins, "sh": [fgm, fga, tpm, tpa, ftm, fta]}


def fetch_history_gamelogs(M, seasons=None, force=False, log=print):
    """Fetch and permanently cache prior-season NBA regular-season gamelogs from ESPN's public athlete API,
    scored with this league's exact scoring settings. Cached per season in `.history_gamelogs_{season}.json`."""
    cur_s = int(M.cfg["season"])
    seasons = seasons or [cur_s - 1, cur_s - 2]
    scoring = league_scoring_map((getattr(M, "L", None) or {}).get("settings"))
    pids = sorted(M.P.keys())
    out = {}
    for s in seasons:
        path = HIST_LOGS_FMT.format(season=s)
        cached = {}
        if not force and os.path.exists(path):
            try:
                doc = json.load(open(path))
                if doc.get("scoring") == scoring:
                    cached = {int(k): v for k, v in (doc.get("players") or {}).items()}
            except (OSError, ValueError):
                cached = {}
        missing = [pid for pid in pids if pid not in cached]
        if missing and not M.offline:
            import requests
            from concurrent.futures import ThreadPoolExecutor
            log(f"  fetching {s - 1}-{str(s)[-2:]} gamelogs for {len(missing)} players...")
            url = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{pid}/gamelog"

            def one(pid):
                try:
                    r = requests.get(url.format(pid=pid), params={"season": s}, timeout=15)
                    if not r.ok:
                        return pid, []
                    d = r.json()
                    names = d.get("names") or []
                    ev_meta = d.get("events") or {}
                    games = []
                    for st in d.get("seasonTypes") or []:
                        if "regular" not in str(st.get("displayName") or "").lower():
                            continue
                        for cat in st.get("categories") or []:
                            for ev in cat.get("events") or []:
                                row = score_espn_gamelog_row(names, ev.get("stats") or [], scoring)
                                if not row:
                                    continue
                                meta = ev_meta.get(str(ev.get("eventId"))) or {}
                                gdate = str(meta.get("gameDate") or "")[:10]
                                opp = (meta.get("opponent") or {}).get("id")
                                tm = (meta.get("team") or {}).get("id")
                                row["d"] = gdate
                                row["opp"] = int(opp) if str(opp or "").isdigit() else None
                                row["team"] = int(tm) if str(tm or "").isdigit() else None
                                games.append(row)
                    games.sort(key=lambda g: g.get("d", ""))
                    return pid, games
                except Exception:  # noqa: BLE001
                    return pid, []

            with ThreadPoolExecutor(8) as ex:
                for pid, gs in ex.map(one, missing):
                    cached[pid] = gs
            try:
                fd, tmp = tempfile.mkstemp(dir=HERE, prefix=".hist_", suffix=".tmp")
                with os.fdopen(fd, "w") as f:
                    json.dump({"season": s, "scoring": scoring, "made": dt.date.today().isoformat(),
                               "players": {str(k): v for k, v in cached.items()}}, f, separators=(",", ":"))
                os.replace(tmp, path)
            except OSError:
                pass
        if cached:
            out[s] = cached
    return out


def multi_season_accuracy(M, prior_logs=None, grid_h=ACC_H, grid_k=ACC_K, min_proj=25.0):
    """Validate projections across cached prior NBA seasons AND the current season using the exact same
    two-stage Bayesian + shooting-luck + age formula. Returns pooled and per-season metrics, early/mid/late
    season splits, shooting-luck/age ablation, and walk-forward opponent & B2B checks on full seasons."""
    cur_s = int(M.cfg["season"])
    cur_h, cur_k = M.cfg["recency_half_life_games"], M.cfg["prior_weight_games"]
    k0 = getattr(M, "shrink_k", 0)
    a_test = float(M.cfg.get("shooting_regression", 0.75) or 0.0) or 0.75
    if prior_logs is None:
        scoring = league_scoring_map((getattr(M, "L", None) or {}).get("settings"))
        prior_logs = {}
        for s in (cur_s - 1, cur_s - 2):
            path = HIST_LOGS_FMT.format(season=s)
            if os.path.exists(path):
                try:
                    doc = json.load(open(path))
                    if doc.get("scoring") == scoring:
                        prior_logs[s] = {int(k): v for k, v in (doc.get("players") or {}).items()}
                except (OSError, ValueError):
                    pass
    eval_seasons = [s for s in sorted(prior_logs) if s == cur_s - 1 and sum(len(v) for v in prior_logs[s].values()) >= 500]
    if not eval_seasons:
        return None
    hs = list(dict.fromkeys(list(grid_h) + [cur_h]))
    ks = list(dict.fromkeys(list(grid_k) + [cur_k]))
    VARS = [("None (raw points, last season as is)", 0.0, False), ("Shooting luck only", a_test, False),
            ("Age only", 0.0, True), ("Shooting luck + age", a_test, True)]
    obs = {(h, k): [] for h in hs for k in ks}
    vpred = {v[0]: [] for v in VARS}
    meta_rows = []  # (season, pid, game_idx, y, f10, base_sa, base_la, cov, opp, grp, b2b, sp_ord)

    def _eval_season(season_id, player_records):
        for rec in player_records:
            lg = rec["games"]
            if len(lg) < 2:
                continue
            pts_raw = np.array([g["pts"] for g in lg], dtype=float)
            mins_raw = np.array([g.get("min", 0.0) for g in lg], dtype=float)
            has_mins = bool((mins_raw > 0).all())
            S = np.array([g["sh"] for g in lg], dtype=float)
            p_fake = {"last_avg": rec["last_avg"], "last_gp": rec["last_gp"], "last_sh": rec["last_sh"],
                      "age": rec["age"]}
            has_last = rec["last_avg"] is not None and rec["last_gp"] >= 10
            lgp = rec["last_gp"] if has_last else 0
            for j in range(1, len(pts_raw)):
                hist, la = adjusted_inputs(M, p_fake, S, pts_raw, j)
                sa = float(hist.mean())
                m_hist = mins_raw[:j] if (has_mins and j >= 3) else None
                for name, al, ag in VARS:
                    hv, lv = adjusted_inputs(M, p_fake, S, pts_raw, j, alpha=al, age_on=ag)
                    vpred[name].append(bayes_projection(hv, cur_h, cur_k, lv if has_last else None, lgp, k_new=k0, repl=M.repl, mins=m_hist)[0])
                for h in hs:
                    for k in ks:
                        obs[(h, k)].append(bayes_projection(hist, h, k, la if has_last else None, lgp, k_new=k0, repl=M.repl, mins=m_hist)[0])
                    if h == cur_h:
                        w = np.ones(j) if h is None else _wts(j, h)
                        W = float(w.sum())
                        weff = float(W * W / (w * w).sum())
                        hr = pts_raw[:j]
                        v = float((w * (hr - float((w * hr).sum() / W)) ** 2).sum() / W)
                        mu = obs[(cur_h, cur_k)][-1]
                        psd = 0.3 * mu + 4
                        sd = np.sqrt((weff * v * (j / (j - 1) if j > 1 else 1) + 6 * psd ** 2) / (weff + 6))
                        k_cur = effective_prior_games(cur_k, lgp, has_last, k0)
                        n_info = j + (k_cur if has_last else max(float(k0), 3.0))
                        pred_sd = np.sqrt(sd ** 2 + (sd ** 2) / max(1.0, n_info))
                        cov = abs(pts_raw[j] - mu) <= 1.2816 * pred_sd
                f10 = float(pts_raw[j:j + 10].mean()) if len(pts_raw) - j >= 5 else np.nan
                gcur = lg[j]
                meta_rows.append((season_id, rec["pid"], j + 1, float(pts_raw[j]), f10,
                                  float(pts_raw[:j].mean()),
                                  float(rec["last_avg"]) if has_last else float(pts_raw[:j].mean()),
                                  bool(cov), gcur.get("opp"), rec["grp"], bool(gcur.get("b2b")), int(gcur.get("sp", j))))

    # Build prior season records (e.g. 2025-26 using 2024-25 as prior)
    for s in eval_seasons:
        prev_map = prior_logs.get(s - 1, {})
        recs = []
        for pid, gs in prior_logs[s].items():
            if len(gs) < 2 or pid not in M.P:
                continue
            p = M.P[pid]
            prev = prev_map.get(pid) or []
            last_gp = len(prev)
            last_avg = float(np.mean([g["pts"] for g in prev])) if last_gp >= 10 else None
            last_sh = tuple(float(sum(g["sh"][i] for g in prev)) for i in range(6)) if last_gp >= 10 else None
            # annotate b2b and ordinal day within season
            games = []
            prev_d = None
            d0 = None
            for g in gs:
                gd = dt.date.fromisoformat(g["d"]) if g.get("d") else None
                if d0 is None and gd is not None:
                    d0 = gd
                b2b = bool(gd and prev_d and (gd - prev_d).days == 1)
                sp_ord = (gd - d0).days + 1 if (gd and d0) else len(games) + 1
                games.append({"pts": g["pts"], "min": g.get("min", 0.0), "sh": g["sh"], "opp": g.get("opp"), "b2b": b2b, "sp": sp_ord})
                prev_d = gd
            age = (p["age"] - (cur_s - s)) if p.get("age") is not None else None
            recs.append({"pid": pid, "games": games, "last_avg": last_avg, "last_gp": last_gp,
                         "last_sh": last_sh, "age": age, "grp": POS_GROUP.get(p.get("pos"), "F")})
        _eval_season(s, recs)

    # Also include current season for pooled multi-season view
    cur_recs = []
    for p in M.P.values():
        lg = sorted((s_, l) for s_, l in p["all_logs"].items() if l["min"] > 0)
        if len(lg) < 2:
            continue
        tg = M.games.get(p["team"], ())
        opp_team = getattr(M, "opp_team", {}) or {}
        games = [{"pts": l["pts"], "min": l["min"], "sh": l.get("sh", (0,) * 6), "opp": opp_team.get((p["team"], s_)),
                  "b2b": (s_ - 1) in tg, "sp": s_} for s_, l in lg]
        cur_recs.append({"pid": p["id"], "games": games, "last_avg": p["last_avg"], "last_gp": p["last_gp"],
                         "last_sh": p.get("last_sh"), "age": p.get("age"), "grp": POS_GROUP.get(p.get("pos"), "F")})
    _eval_season(cur_s, cur_recs)

    mdf = pd.DataFrame(meta_rows, columns=["season", "pid", "gnum", "y", "f10", "sa", "la", "cov", "opp", "g", "b2b", "sp"])
    cur = np.array(obs[(cur_h, cur_k)])
    mdf["b"] = cur
    rel = cur >= min_proj
    y, pid = mdf.y.values, mdf.pid.values
    # Per-season summary
    srows = []
    for label, mask in [(f"{s - 1}-{str(s)[-2:]}", (mdf.season == s).values) for s in eval_seasons + [cur_s]] + [("All seasons pooled", np.ones(len(mdf), bool))]:
        m_ = mask & rel
        if not m_.sum():
            continue
        e = y[m_] - cur[m_]
        e_sa = y[m_] - mdf.sa.values[m_]
        e_la = y[m_] - mdf.la.values[m_]
        srows.append({"season": label, "games_25+": int(m_.sum()), "players": int(mdf.loc[m_, "pid"].nunique()),
                      "model_rmse": round(float(np.sqrt((e ** 2).mean())), 2),
                      "season_avg_rmse": round(float(np.sqrt((e_sa ** 2).mean())), 2),
                      "last_season_rmse": round(float(np.sqrt((e_la ** 2).mean())), 2),
                      "bias": round(float(e.mean()), 2),
                      "cov80_pct": round(100.0 * float(mdf.loc[m_, "cov"].mean()), 1)})
    # Early / mid / late season split (pooled)
    phases = []
    for lab, lo_, hi_ in (("Games 2–15 (early)", 2, 15), ("Games 16–40 (mid)", 16, 40), ("Games 41+ (late)", 41, 200)):
        m_ = rel & (mdf.gnum.values >= lo_) & (mdf.gnum.values <= hi_)
        if m_.sum() < 50:
            continue
        e = y[m_] - cur[m_]
        phases.append({"phase": lab, "games": int(m_.sum()), "model_rmse": round(float(np.sqrt((e ** 2).mean())), 2),
                       "season_avg_rmse": round(float(np.sqrt(((y[m_] - mdf.sa.values[m_]) ** 2).mean())), 2),
                       "bias": round(float(e.mean()), 2), "cov80_pct": round(100.0 * float(mdf.loc[m_, "cov"].mean()), 1)})
    # Pooled (H, k) grid
    grows = []
    for (h, k), pr in obs.items():
        pr = np.array(pr)
        e = y[rel] - pr[rel]
        grows.append({"half_life_games": "all equal" if h is None else h, "prior_weight_games": k,
                      "rmse": round(float(np.sqrt((e ** 2).mean())), 2), "mae": round(float(np.abs(e).mean()), 2),
                      "bias": round(float(e.mean()), 2), "current": "yes" if (h, k) == (cur_h, cur_k) else "",
                      "_hi": hs.index(h), "_k": k})
    grid = pd.DataFrame(grows).sort_values("rmse").reset_index(drop=True)
    best = grid.iloc[0]
    best_h, best_k = hs[int(best["_hi"])], int(best["_k"])
    best_pred = np.array(obs[(best_h, best_k)])
    t_best = _cluster_t((y[rel] - cur[rel]) ** 2 - (y[rel] - best_pred[rel]) ** 2, pid[rel])
    gain_best = float(np.sqrt(((y[rel] - cur[rel]) ** 2).mean()) - np.sqrt(((y[rel] - best_pred[rel]) ** 2).mean()))
    # Shooting luck + age ablation pooled
    f10 = mdf.f10.values
    m10 = rel & ~np.isnan(f10)
    v0 = np.array(vpred[VARS[0][0]])
    arows = []
    for name, _, _ in VARS:
        pr = np.array(vpred[name])
        e1, e10 = y[rel] - pr[rel], f10[m10] - pr[m10]
        tt = _cluster_t((f10[m10] - v0[m10]) ** 2 - (f10[m10] - pr[m10]) ** 2, pid[m10]) if name != VARS[0][0] else None
        arows.append({"projection": name, "rmse_next_game": round(float(np.sqrt((e1 ** 2).mean())), 3),
                      "rmse_next_10_avg": round(float(np.sqrt((e10 ** 2).mean())), 3),
                      "t_vs_none": round(-tt, 2) if tt is not None else None})
    # Full prior-season walk-forward checks for opponents & B2B
    full_s = eval_seasons[-1]
    sub_full = mdf[(mdf.season == full_s) & (mdf.gnum >= 4)].rename(columns={"y": "a"})
    opp_full = opponent_check(sub_full) if sub_full["opp"].notna().sum() > 800 else None
    b2b_full = b2b_check(sub_full) if sub_full["b2b"].sum() > 200 else None
    return {
        "seasons": pd.DataFrame(srows), "phases": pd.DataFrame(phases),
        "grid": grid.drop(columns=["_hi", "_k"]), "adjust": pd.DataFrame(arows),
        "best": (best_h, best_k), "current": (cur_h, cur_k), "gain": gain_best, "t": t_best,
        "opp_full": opp_full, "b2b_full": b2b_full, "full_season": f"{full_s - 1}-{str(full_s)[-2:]}",
        "n_rel": int(rel.sum()), "n_all": int(len(mdf)), "n10": int(m10.sum()),
    }


def multi_season_html(ms):
    if not ms:
        return ("<h2>Multi-season projection validation</h2><p>No cached prior-season gamelogs yet. "
                "Run <code>python fantasy_model.py accuracy --fetch-history</code> once to download and cache "
                "prior NBA seasons for high-power validation.</p>")
    bh, bk = ms["best"]
    fmt_h = lambda h: "all games equal" if h is None else f"{h} games"
    extras = []
    if ms.get("opp_full"):
        o = ms["opp_full"]
        extras.append(f"Full {ms['full_season']} opponent matchup walk-forward ({o['n']:,} games): "
                      f"RMSE {o['rmse_base']:.2f} → {o['rmse_adj']:.2f} ({o['gain']:+.2f}, t = {o['t']:.1f}, "
                      f"corr = {o['corr']:.2f}, helps = {o['helps']}).")
    if ms.get("b2b_full"):
        b = ms["b2b_full"]
        extras.append(f"Full {ms['full_season']} back-to-back scoring walk-forward ({b['n']:,} games): "
                      f"RMSE {b['rmse_base']:.2f} → {b['rmse_adj']:.2f} ({b['gain']:+.2f}, t = {b['t']:.1f}, "
                      f"helps = {b['helps']}).")
    return ("<h2>Multi-season projection validation</h2>"
            f"<p>Evaluated across {ms['n_rel']:,} games projected 25+ ({ms['n_all']:,} games total) spanning "
            f"cached prior NBA seasons plus this season. Best pooled setting: half-life {fmt_h(bh)}, prior weight {bk} "
            f"({ms['gain']:+.2f} RMSE vs current, t = {ms['t']:.1f}).</p>"
            + tbl(ms["seasons"])
            + "<h3>By stage of the season (pooled)</h3>" + tbl(ms["phases"])
            + f"<h3>Shooting luck and age adjustments across all seasons ({ms['n10']:,} games with 10-game follow-ups)</h3>"
            + tbl(ms["adjust"])
            + ("<p>" + " ".join(extras) + "</p>" if extras else "")
            + "<h3>Top pooled (half-life, prior weight) settings</h3>" + tbl(ms["grid"].head(10)))


def accuracy_html(acc):
    if not acc:
        return "<h2>Projection accuracy</h2><p>Not enough games yet.</p>"
    bh, bk = acc["best"]
    ch, ck = acc["current"]
    fmt_h = lambda h: "all games equal" if h is None else f"{h} games"
    if acc["recommend"]:
        rec = (f"<b>Recommended:</b> change the settings to <code>\"recency_half_life_games\": "
               f"{'1000' if bh is None else bh}, \"prior_weight_games\": {bk}</code> (Settings page). "
               f"Typical error drops by {acc['gain']:.2f} points per game, and that holds up across players (t = {acc['t']:.1f}).")
    else:
        rec = (f"<b>Keep the current settings.</b> The best pair (half-life {fmt_h(bh)}, prior weight {bk}) is only "
               f"{acc['gain']:.2f} points per game better, which isn't clearly real (t = {acc['t']:.1f}).")
    if acc.get("edge"):
        rec += " The best pair is at the edge of the range tested, so the ideal setting may lie a little further out."
    cov = acc["coverage80"]
    cov_txt = (f" The model's 80% range (floor to ceiling) contained the real score {cov * 100:.0f}% of the time"
               f"{' (about right)' if cov is not None and 0.75 <= cov <= 0.85 else (' (too narrow)' if cov is not None and cov < 0.75 else ' (too wide)')}."
               if cov is not None else "")
    return ("<h2>Projection accuracy</h2>"
            f"<p>For every game this season, the projection made before it (only earlier games) versus what he scored: "
            f"{acc['n_rel']:,} games by {acc['n_players']} players projected at {acc['min_proj']:.0f}+ "
            f"({acc['n_all']:,} games in all). Error = real points minus projection; RMSE is the typical miss, "
            f"weighting big misses more. Bias above zero means projections ran low. Current settings: half-life "
            f"{fmt_h(ch)}, prior weight {ck}.{cov_txt}</p><p>{rec}</p>"
            + tbl(acc["baselines"])
            + ("<h3>Shooting luck and age adjustments</h3><p>Same settings, with and without each adjustment. "
               "'Next 10 avg' compares the projection with his average over the next 10 games (5+ needed), which "
               "shows his true level better than one game. Negative t means the adjustment helped "
               f"(below -2 is clear). {acc.get('n10', 0):,} games had 10-game follow-ups.</p>"
               + tbl(acc["adjust"]) if acc.get("adjust") is not None and len(acc["adjust"]) else "")
            + "<h3>Typical miss (RMSE) for each setting: rows are the recency half-life, columns the prior weight</h3>"
            + acc["heat"].round(2).to_html(border=0, classes="dt")
            + "<h3>All settings, best first</h3>" + tbl(acc["grid"].head(15)))


def opponent_html(M, rows=None):
    """Report section: does the opponent matter, how much, and is the model using it."""
    head = "<h2>Opponent matchups</h2>"
    if not getattr(M, "opp_team", None):
        return head + "<p>ESPN's schedule didn't say who played whom, so opponent effects couldn't be measured.</p>"
    rows = pregame_rows(M) if rows is None else rows
    fit, chk, rel = fit_opponents(rows), opponent_check(rows), opp_reliability(rows)
    if not fit:
        return head + "<p>Not enough games yet to measure opponent effects.</p>"
    T = fit["table"].sort_values("f", ascending=False)
    hi, lo = T.iloc[0], T.iloc[-1]
    ab = lambda o: M.abbr.get(o, str(o))
    pct = lambda f: f"{(f - 1) * 100:+.1f}%"
    parts = [f"<p>For {fit['n']:,} games by players projected 15+, the model compared what each player scored with "
             f"his projection made before the game, grouped by opponent. After removing what chance alone explains, "
             f"opponents shift scoring by about <b>±{fit['tau'] * 100:.1f}%</b> (one standard deviation across teams). "
             f"The best matchup is <b>{ab(T.index[0])}</b> ({pct(hi.f)}) and the worst is <b>{ab(T.index[-1])}</b> "
             f"({pct(lo.f)}). For a 35-point player that's {35 * (hi.f - 1):+.1f} versus {35 * (lo.f - 1):+.1f} points "
             f"a game, against a typical miss of about {chk['rmse_base'] if chk else 12:.0f} points on any one game.</p>"]
    if fit["tau_g"] > 0.005:
        parts.append(f"<p>On top of that, some teams are easier or harder on one position group "
                     f"(±{fit['tau_g'] * 100:.1f}% more), shown in the guards, forwards and centers columns.</p>")
    else:
        parts.append("<p>Position groups didn't differ by more than chance, so each team's factor is the same "
                     "for guards, forwards and centers.</p>")
    if rel:
        verdict = ("mostly chance" if rel["r"] < 0.15 else "partly real" if rel["r"] < 0.4 else "fairly consistent")
        parts.append(f"<p><b>Is it real?</b> Measured separately on alternate days, the two sets of team numbers "
                     f"correlate at r = {rel['r']:.2f} ({verdict}).</p>")
    mode = str(M.cfg.get("opponent_adjustment", "auto")).lower()
    if chk:
        res = (f"Replaying the season a week at a time (opponent numbers from earlier games only), the typical miss "
               f"on {chk['n']:,} games projected 25+ went from {chk['rmse_base']:.2f} to {chk['rmse_adj']:.2f} points "
               f"({-chk['gain']:+.2f}; t = {chk['t']:.1f} across {chk['players']} players). The matchup factor and "
               f"how far players beat their projection correlate at r = {chk['corr']:.2f}.")
        if mode == "auto":
            res += (" <b>That's a clear improvement, so the model is using opponent matchups.</b>" if chk["helps"] else
                    " <b>That isn't a clear improvement, so the model is not using opponent matchups</b> (it checks "
                    "again every run and turns them on once they help).")
        parts.append(f"<p><b>Does it improve projections?</b> {res}</p>")
    if mode in ("on", "true", "yes", "1"):
        parts.append("<p>Your Settings have <code>\"opponent_adjustment\": \"on\"</code>, so it's used regardless.</p>")
    elif mode in ("off", "false", "no", "0"):
        parts.append("<p>Your Settings have <code>\"opponent_adjustment\": \"off\"</code>, so it isn't used.</p>")
    G = fit["gtable"]["f"]
    tab = pd.DataFrame({
        "opponent": [ab(o) for o in T.index],
        "games": T.n.values,
        "scored_vs_projection_pct": ((T.raw - 1) * 100).round(1).values,
        "factor_used_pct": ((T.f - 1) * 100).round(1).values,
        **{f"{GROUP_NAME[g]}_pct": [round((G.get((o, g), T.f[o]) - 1) * 100, 1) for o in T.index] for g in "GFC"},
    })
    return (head + "".join(parts) + "<p class='note'>scored_vs_projection_pct is the raw difference; factor_used_pct is "
            "after shrinking toward zero for chance. Positive = easier matchup.</p>" + tbl(tab))


def _fmt_choice(ch):
    if ch == "points":
        return "points (recent games' points)"
    return (f"minutes × points per minute (minutes half-life {ch[0]} games)" if ch[1] == 1 else
            f"half points, half minutes-based (minutes half-life {ch[0]} games)")


def projection_method_html(M, df=None):
    """Report section: points-based versus minutes-based projections."""
    head = "<h2>Minutes-based projections</h2>"
    df = pregame_rows(M) if df is None else df
    chk = projection_method_check(df)
    if not chk:
        return head + "<p>Not enough games yet to compare projection methods.</p>"
    mode = str(M.cfg.get("projection_method", "auto")).lower()
    tab = chk["table"].drop(columns=["choice"]).rename(columns={"rmse": "typical_miss", "gain": "better_by"})
    tab[["typical_miss", "better_by", "t"]] = tab[["typical_miss", "better_by", "t"]].round(2)
    txt = (f"<p>Instead of averaging recent points, a minutes-based projection predicts minutes from the last few "
           f"games and multiplies by points per minute (a slow-moving 20-game average). It reacts faster to role "
           f"changes. Tested on {chk['n']:,} games by {chk['players']} players projected 25+, each projection using "
           f"only earlier games. The best version, {_fmt_choice(chk['best'])}, misses by {chk['gain']:+.2f} points "
           f"less per game than the current method (t = {chk['t']:.1f}).</p>").replace(
               f"misses by {chk['gain']:+.2f} points less", f"misses by {abs(chk['gain']):.2f} points "
               f"{'less' if chk['gain'] >= 0 else 'more'}")
    if mode == "auto":
        txt += ("<p><b>That's a clear improvement, so the model now projects this way.</b></p>" if chk["helps"] else
                "<p><b>That isn't a clear improvement (it needs 0.05+ points and t ≥ 2), so the model keeps "
                "projecting from points.</b> It re-checks every run.</p>")
    else:
        txt += f"<p>Your Settings have <code>\"projection_method\": \"{mode}\"</code>.</p>"
    return head + txt + tbl(tab)


def b2b_html(M, df=None, av=None):
    """Report section: second nights of back-to-backs, for scoring and for resting."""
    head = "<h2>Back-to-backs</h2>"
    df = pregame_rows(M) if df is None else df
    fit, chk = fit_b2b(df), b2b_check(df)
    parts = []
    if fit:
        parts.append(f"<p><b>Scoring:</b> on {fit['n']:,} second nights of back-to-backs, players scored "
                     f"{(fit['raw'] - 1) * 100:+.1f}% versus their projection, compared with other nights "
                     f"(± {fit['se'] * 100:.1f}% from chance). After shrinking for chance the model would use "
                     f"{(fit['f'] - 1) * 100:+.1f}%.")
        if chk:
            parts[-1] += (f" Replayed week by week, that changed the typical miss on games projected 25+ from "
                          f"{chk['rmse_base']:.2f} to {chk['rmse_adj']:.2f} (t = {chk['t']:.1f}).")
        mode = str(M.cfg.get("back_to_back_adjustment", "auto")).lower()
        if mode == "auto":
            parts[-1] += (" <b>The model is using it.</b>" if chk and chk["helps"] else
                          " <b>Not a clear improvement, so the model doesn't use it.</b>")
        parts[-1] += "</p>"
    else:
        parts.append("<p>Not enough back-to-back games yet to measure scoring.</p>")
    if av is not None and len(av):
        x = av[(av.p >= 0.85)]
        if len(x) > 200:
            g = (x.groupby([x.star.map({True: f"Projected {STAR:.0f}+", False: f"Under {STAR:.0f}"}),
                            x.b2b.map({True: "2nd night of back-to-back", False: "Other nights"})])
                  .agg(games=("played", "size"), model_pct=("p", "mean"), played_pct=("played", "mean")))
            g[["model_pct", "played_pct"]] = (g[["model_pct", "played_pct"]] * 100).round(1)
            parts.append("<p><b>Resting:</b> how often players the model gave an 85%+ chance really played. "
                         "The chance-of-playing check below learns from any gap here.</p>"
                         + tbl(g.reset_index().rename(columns={"star": "players", "b2b": "night"})))
    return head + "".join(parts)


def availability_html(chk, av):
    """Report section: is the chance of playing right?"""
    head = "<h2>Chance of playing</h2>"
    if av is None or not len(av):
        return head + "<p>Not enough days to check yet.</p>"
    known_out = av[av.p == 0]
    parts = [f"<p>Every morning this season was replayed with only what was known then (stats, missed games, "
             f"injury news as published), and the model's chance of playing for each of the next 7 days was "
             f"compared with whether the player played: {len(av):,} player-games.</p>"]
    bins = [0, 0.0001, 0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.97, 1.0001]
    lab = ["0% (ruled out)", "1-20%", "20-40%", "40-60%", "60-75%", "75-85%", "85-92%", "92-97%", "97%+"]
    r = chk["replayed"] if chk else None
    t = av.assign(bin=pd.cut(av.p, bins, labels=lab, right=False))
    tab = t.groupby("bin", observed=True).agg(games=("played", "size"), model_said_pct=("p", "mean"),
                                              played_pct=("played", "mean"))
    pc = [c for c in tab.columns if c.endswith("_pct")]
    tab[pc] = (tab[pc] * 100).round(1)
    htab = None
    if r is not None:  # the players recalibration covers, judged on weeks it hadn't seen
        htab = (r.assign(bin=pd.cut(r.p, bins, labels=lab, right=False))
                .groupby("bin", observed=True).agg(games=("played", "size"), model_said_pct=("p", "mean"),
                                                   played_pct=("played", "mean"), after_recalibration_pct=("pc", "mean")))
        hc = [c for c in htab.columns if c.endswith("_pct")]
        htab[hc] = (htab[hc] * 100).round(1)
        b2 = r.assign(players=r.star.map({True: f"Projected {STAR:.0f}+", False: f"Under {STAR:.0f}"}),
                      night=r.b2b.map({True: "2nd night of back-to-back", False: "Other nights"}))
        b2 = b2.groupby(["players", "night"]).agg(games=("played", "size"), model_said_pct=("p", "mean"),
                                                  played_pct=("played", "mean"), after_recalibration_pct=("pc", "mean"))
        b2[hc] = (b2[hc] * 100).round(1)
    hz = av[av.p > 0]
    hz = hz.assign(when=np.select([hz.h == 0, hz.h <= 2], ["Today", "1-2 days ahead"], "3-6 days ahead"))
    hz = hz.groupby("when").agg(games=("played", "size"), model_said_pct=("p", "mean"), played_pct=("played", "mean"))
    hz[["model_said_pct", "played_pct"]] = (hz[["model_said_pct", "played_pct"]] * 100).round(1)
    if len(known_out):
        parts.append(f"<p>Players the model counted as certainly out played {known_out.played.mean() * 100:.1f}% "
                     f"of the time ({len(known_out):,} games). In these replays injuries are inferred from missed "
                     f"games and news; live, ESPN's injury status is also used, which is more reliable.</p>")
    if chk:
        parts.append(f"<p><b>Is it right?</b> Brier score (average squared miss; lower is better) was "
                     f"{chk['brier_raw']:.4f} for players with no injury status or note. Recalibrated from earlier "
                     f"weeks only (using back-to-backs, stars and how far ahead the game is), it would have been "
                     f"{chk['brier_cal']:.4f} ({-chk['gain']:+.4f}, t = {chk['t']:.1f} across {chk['players']} players). ")
        parts[-1] += ("<b>That's a clear improvement, so the model now recalibrates its chances this way.</b></p>"
                      if chk["helps"] else
                      "<b>That isn't a clear improvement, so the chances are used as they are.</b></p>")
    out = head + "".join(parts)
    if htab is not None:
        out += ("<h3>Players with no injury status or note (what recalibration covers), on weeks it hadn't seen</h3>"
                + tbl(htab.reset_index()) + tbl(b2.reset_index()))
    return (out + "<h3>Everyone, by the model's chance (injured players' chances in replays come from missed "
            "games and news only)</h3>" + tbl(tab.reset_index()) + "<h3>By how far ahead</h3>" + tbl(hz.reset_index()))


def gain_diag_html(df, pickups, gc):
    """Backtest section: why planners' predicted gains run high, and whether the correction works."""
    head = "<h2>Why predicted gains run high</h2>"
    names = [(k, lab) for k, lab in (("greedy", "Greedy"), ("combo", "Combination"), ("milp", "Integer program"))
             if f"{k}_gap_failed" in df and df[f"{k}_gap_failed"].notna().any()]
    if not names:
        return head + "<p>Not available for this backtest.</p>"
    rows = []
    for k, lab in names:
        d = df[df[f"{k}_gap_failed"].notna()]
        rows.append({"planner": lab, "predicted_gain": d[f"{k}_gain_pred"].mean(),
                     "lost_to_failed_pickups": -d[f"{k}_gap_failed"].mean(),
                     "lost_to_sitting_more_than_expected": -d[f"{k}_gap_games"].mean(),
                     "lost_to_fewer_points_per_game": -d[f"{k}_gap_points"].mean(),
                     "real_gain": d[f"{k}_gain_real"].mean()})
    t = pd.DataFrame(rows)
    t.iloc[:, 1:] = t.iloc[:, 1:].round(1)
    tot = {c: -t[c].mean() for c in t.columns if c.startswith("lost_")}
    big = max(tot, key=tot.get)
    why = {"lost_to_failed_pickups": "pickups that would have failed (another team owned the player, or he was on waivers)",
           "lost_to_sitting_more_than_expected": "added and kept players sitting out more often than the model expected",
           "lost_to_fewer_points_per_game": "players scoring fewer points per game than projected"}
    parts = [f"<p>Points per team-week. Predicted gain minus the three losses equals the real gain. The biggest "
             f"part is <b>{why[big]}</b>.</p>", tbl(t)]
    later = df[df["gain_ratio_used"] < 1] if "gain_ratio_used" in df else df.iloc[:0]
    if len(later):
        c = []
        for k, lab in names:
            d = later[later[f"{k}_pred_kept"].notna()]
            c.append({"planner": lab, "team_weeks": len(d), "predicted_uncorrected": d[f"{k}_pred_kept"].mean(),
                      "predicted_corrected": d[f"{k}_gain_pred_cal"].mean(), "real_gain": d[f"{k}_gain_real"].mean()})
        c = pd.DataFrame(c)
        c.iloc[:, 2:] = c.iloc[:, 2:].round(1)
        parts.append("<h3>Does the correction work?</h3><p>From the second week on, each week's predictions were "
                     "scaled by what earlier weeks' moves really delivered (pickups that would have failed left out, "
                     "since live moves made today can't fail). The planners also used the scaled gains when deciding, "
                     "so marginal moves had to clear a higher bar. Corrected predictions should be close to the real "
                     "gain.</p>" + tbl(c))
    if gc:
        parts.append(f"<p><b>Saved for the live model:</b> expected gains are now multiplied by {gc['ratio']:.2f} "
                     f"(raw ratio {gc['raw']:.2f} over {gc['team_weeks']} team-weeks, pulled slightly toward 1). "
                     f"Set <code>\"gain_calibration\": \"off\"</code> in Settings to turn it off.</p>")
    if pickups is not None and len(pickups):
        pk = pickups.assign(sample=np.select(
            [pickups.last_season, pickups.games_so_far < 10, pickups.games_so_far < 20],
            ["has last season", "no last season, under 10 games", "no last season, 10-19 games"],
            "no last season, 20+ games"))
        g = pk.groupby("sample").agg(pickups=("player", "size"), exp_games=("exp_games", "sum"), games=("games", "sum"),
                                     proj=("proj_pts_when_played", "sum"), real=("real_pts_when_played", "sum"))
        g["games_vs_expected_pct"] = (100 * (g.games / g.exp_games - 1)).round(1)
        g["points_per_game_vs_projected_pct"] = (100 * (g.real / g.proj - 1)).round(1)
        g = g.drop(columns=["proj", "real"]).round(1)
        parts.append("<h3>Every pickup the planners made, by how much was known about the player</h3>"
                     "<p>Negative = he played fewer games, or scored less per game, than projected. Players with "
                     "few games and no last season are where a hot start is most likely to be luck.</p>"
                     + tbl(g.reset_index()))
    return head + "".join(parts)


def shrink_html(M):
    chk = getattr(M, "shrink_check", None)
    head = "<h2>Players with little history</h2>"
    if not chk or chk.get("table") is None:
        n = (chk or {}).get("n", 0)
        return head + f"<p>Only {n} games so far by players projected 20+ with no usable last season: not enough to test.</p>"
    tab = chk["table"].round(2).rename(columns={"pull_games": "games_of_replacement_level_added", "rmse": "typical_miss",
                                                "gain": "better_by"})
    mode = str(M.cfg.get("small_sample_shrink", "auto")).lower()
    txt = (f"<p>Players with no usable last season are projected from this season alone. This tests adding a few "
           f"games' worth of replacement level ({M.repl:.1f} points) to their average, on "
           f"{chk['n']:,} of their games projected 20+ ({chk['players']} players). Best: {chk['best']} games, "
           f"{chk['gain']:+.2f} points per game (t = {chk['t']:.1f}). Bias above zero means projections ran low.</p>")
    if mode == "auto":
        txt += ("<p><b>That's a clear improvement, so the model now does this.</b></p>" if chk["helps"] else
                "<p><b>Not a clear improvement, so the model doesn't.</b></p>")
    return head + txt + tbl(tab)


def run_backtest(M, weeks, teams, sims=2000, beam=5, expand=5, log=print, solver=True):
    """Replay past weeks: rewind to each week's start, let both planners pick moves with only
    the information available then, and score every plan with what players actually scored."""
    api, M.api = M.api, None
    bt = copy.deepcopy(M)
    M.api = api
    bt.cfg["streamer_simulations"] = sims
    bt.cfg["simulations"] = sims
    bt.cfg["keep"] = []
    rows = []
    waiver_days = int(bt.cfg.get("waiver_days", 2))
    # who owned whom on every past day: {day: {team: {player ids}}}
    day_team = {sp_: {t: {e["id"] for e in es} for t, es in r.items()}
                for days in bt.history_daily.values() for sp_, r in days.items()}
    bt.stream_hist = {}
    pickups = []
    use_gc = str(bt.cfg.get("gain_calibration", "auto")).lower() not in ("off", "false", "no", "0")
    for w in weeks:
        if w not in bt.history:
            continue
        sp0 = bt.week_sps(w)[0]
        bt.snapshot(sp0, bt.history[w])
        # what earlier weeks' moves really delivered versus predicted (none of this week's results)
        gc = gain_ratio_from(pd.DataFrame([r_ for r_ in rows if r_["week"] < w])) if (use_gc and rows) else None
        bt.gain_ratio = gc["ratio"] if gc else 1.0
        # players dropped within the waiver period can't be picked up yet
        for d in range(sp0 - waiver_days + 1, sp0 + 1):
            a, b = day_team.get(d - 1), day_team.get(d)
            if a and b:
                gone = set().union(*a.values()) - set().union(*b.values())
                for pid in gone:
                    if pid in bt.P and bt.P[pid]["fa"]:
                        bt.P[pid]["waivers"] = True
        # each team's streaming, as measured in earlier weeks only
        earlier = [g for wk, gs in bt.stream_hist.items() if wk < w for g in gs.values()]
        league_avg = float(np.mean(earlier)) if earlier else bt.cfg["opp_stream_default"]
        bt.stream_est = {t: float(np.mean([bt.stream_hist[wk][t] for wk in bt.stream_hist if wk < w and t in bt.stream_hist[wk]]))
                         if any(wk < w and t in bt.stream_hist[wk] for wk in bt.stream_hist) else league_avg
                         for t in bt.teams}
        log(f"week {w}: {len(bt.news_used)} players' injury status taken from news")
        for tid in teams:
            act = bt.actual_result(tid, w)
            if not act or tid not in bt.history[w]:
                continue
            me_act, opp_act, opp = act
            bt.me = tid
            sps = bt.week_sps(w)
            base_exp = bt.exp_pts(tid, sps)
            g = bt.plan(w)
            b = bt.plan_beam(w, beam=beam, expand=expand)
            q = bt.plan_milp(w) if solver else {"plan": None, "steps": [], "end": {"win": np.nan}}
            daily_steps = []
            if solver:
                daily_steps = replay_daily(bt, tid, w, day_team, waiver_days)
                bt.snapshot(sp0, bt.history[w])  # back to the week's start for scoring
                mark_waivers(bt, sp0, day_team, waiver_days)
                bt.me = tid
            pd_, fail_d, n_d = realistic_plan(daily_steps, tid, day_team, waiver_days)
            reald = bt.realized(tid, w, pd_) if solver else np.nan
            real0 = bt.realized(tid, w)
            pg_, fail_g, n_g = realistic_plan(g["steps"], tid, day_team, waiver_days)
            pb_, fail_b, n_b = realistic_plan(b["steps"], tid, day_team, waiver_days)
            pq_, fail_q, n_q = realistic_plan(q["steps"], tid, day_team, waiver_days)
            realg = bt.realized(tid, w, pg_)
            realb = bt.realized(tid, w, pb_)
            realq = bt.realized(tid, w, pq_) if solver else np.nan
            # where predicted gains go: pickups that fail, players sitting more than expected, fewer points
            mid0 = bt.realized_proj(tid, w)
            diag = {}
            for k_, full, kept, real_ in (("greedy", g["plan"], pg_, realg), ("combo", b["plan"], pb_, realb),
                                           ("milp", q["plan"], pq_, realq)):
                if full is None:
                    continue
                pa = bt.exp_pts(tid, sps, full) - base_exp
                pk = bt.exp_pts(tid, sps, kept) - base_exp
                mid = bt.realized_proj(tid, w, kept) - mid0
                diag.update({f"{k_}_pred_kept": round(pk, 1), f"{k_}_gap_failed": round(pa - pk, 1),
                             f"{k_}_gap_games": round(pk - mid, 1), f"{k_}_gap_points": round(mid - (real_ - real0), 1),
                             f"{k_}_gain_pred_cal": round(pk * bt.gain_ratio, 1)})
                pickups += bt.pickup_report(tid, w, kept, k_)
            # the moves this team really made, scored the same way
            days = {sp: r[tid] for sp, r in bt.history_daily.get(w, {}).items() if tid in r}
            have_days = len(days) == len(sps)
            realh = bt.realized(tid, w, daily={sp: [e["id"] for e in es if e["slot"] != 13] for sp, es in days.items()}) \
                if have_days else np.nan
            hist_moves, prev = 0, {e["id"] for e in bt.history[w][tid]}
            for sp in sorted(days):
                cur = {e["id"] for e in days[sp]}
                hist_moves += len(cur - prev)
                prev = cur
            hist_moves = hist_moves if have_days else np.nan
            per = lambda gain, n: round(gain / n, 1) if n else np.nan
            rows.append({
                "week": w, "team": bt.teams[tid]["name"], "opponent": bt.teams.get(opp, {}).get("name", opp),
                "opp_actual": round(opp_act, 1), "your_actual": round(me_act, 1),
                "no_moves_pts": round(real0, 1), "your_moves_pts": round(realh, 1), "greedy_pts": round(realg, 1),
                "combo_pts": round(realb, 1), "milp_pts": round(realq, 1), "daily_pts": round(reald, 1),
                "your_moves_vs_none": round(realh - real0, 1),
                "greedy_gain_real": round(realg - real0, 1), "combo_gain_real": round(realb - real0, 1),
                "milp_gain_real": round(realq - real0, 1), "daily_gain_real": round(reald - real0, 1),
                "greedy_vs_yours": round(realg - realh, 1), "combo_vs_yours": round(realb - realh, 1),
                "milp_vs_yours": round(realq - realh, 1), "daily_vs_yours": round(reald - realh, 1),
                "your_moves": hist_moves,
                "your_pts_per_move": per(realh - real0, hist_moves),
                "greedy_pts_per_move": per(realg - real0, n_g),
                "combo_pts_per_move": per(realb - real0, n_b),
                "milp_pts_per_move": per(realq - real0, n_q), "daily_pts_per_move": per(reald - real0, n_d),
                "greedy_failed_pickups": fail_g, "combo_failed_pickups": fail_b, "milp_failed_pickups": fail_q, "daily_failed_pickups": fail_d,
                "opp_stream_expected": round(bt.opp_stream_gain(opp, w), 1),
                "lineup_gap": round(me_act - realh, 1),
                "greedy_gain_pred": round(bt.exp_pts(tid, sps, g["plan"]) - base_exp, 1),
                "combo_gain_pred": round(bt.exp_pts(tid, sps, b["plan"]) - base_exp, 1),
                "milp_gain_pred": round(bt.exp_pts(tid, sps, q["plan"]) - base_exp, 1) if solver else np.nan,
                "greedy_moves": n_g, "combo_moves": n_b, "milp_moves": n_q, "daily_moves": n_d,
                "pred_win_no_moves": round(g["start"]["win"], 3), "pred_win_greedy": round(g["end"]["win"], 3),
                "pred_win_combo": round(b["best"]["win"], 3), "pred_win_milp": round(q["end"]["win"], 3),
                "won_actual": me_act > opp_act, "won_no_moves": real0 > opp_act,
                "won_your_moves": (realh > opp_act) if have_days else np.nan,
                "won_greedy": realg > opp_act, "won_combo": realb > opp_act,
                "won_milp": (realq > opp_act) if solver else np.nan,
                "won_daily": (reald > opp_act) if solver else np.nan,
                "injuries_from_news": "; ".join(
                    f"{bt.P[i]['name']}: {txt}" for i, txt in bt.news_used.items()
                    if i in {e["id"] for e in bt.history[w][tid]} or i in {r["add"] for r in g["steps"] + b["steps"] + q["steps"]}),
                "greedy_plan": " | ".join(bt.move_text(r) for r in g["steps"]),
                "combo_plan": " | ".join(bt.move_text(r) for r in b["steps"]),
                "milp_plan": " | ".join(bt.move_text(r) for r in q["steps"]),
                "daily_plan": " | ".join(f"{bt.label(r['from'])}: add {bt.P[r['add']]['name']}"
                                         + (f", drop {bt.P[r['drop']]['name']}" if r.get("drop") else "") for r in daily_steps),
                "gain_ratio_used": round(bt.gain_ratio, 2), **diag,
            })
            log(f"  week {w} {bt.teams[tid]['name']}: no moves {real0:.0f}, your moves {realh:.0f}, greedy {realg:.0f} "
                f"({len(g['steps'])} moves), combo {realb:.0f} ({len(b['steps'])} moves), "
                f"integer program {realq:.0f} ({len(q['steps'])} moves), daily re-planning {reald:.0f} ({n_d} moves), opponent {opp_act:.0f}")
        # after planning: measure what every team's real pickups added this week (used for later weeks)
        gains = {}
        for t in bt.teams:
            days_t = {sp_: r[t] for sp_, r in bt.history_daily.get(w, {}).items() if t in r}
            if len(days_t) == len(bt.week_sps(w)) and t in bt.history[w]:
                gains[t] = bt.realized(t, w, daily={sp_: [e["id"] for e in es if e["slot"] != 13] for sp_, es in days_t.items()}) \
                    - bt.realized(t, w)
        bt.stream_hist[w] = gains
        for r_ in rows:
            if r_["week"] == w:
                opp_id = next((t for t, tm in bt.teams.items() if tm["name"] == r_["opponent"]), None)
                r_["opp_stream_actual"] = round(gains.get(opp_id, np.nan), 1)
    M.stream_hist = bt.stream_hist
    M.pickup_diag = pd.DataFrame(pickups)
    return pd.DataFrame(rows)


def save_stream_cache(M):
    """Save each team's average points per week from its own pickups, for the live model."""
    per_team = {}
    for gs in getattr(M, "stream_hist", {}).values():
        for t, g in gs.items():
            per_team.setdefault(t, []).append(g)
    if not per_team:
        return None
    out = {"league_id": M.cfg["league_id"], "season": M.cfg["season"], "updated": dt.date.today().isoformat(),
           "teams": {str(t): round(float(np.mean(v)), 1) for t, v in per_team.items()}}
    try:
        with open(STREAM_CACHE, "w") as f:
            json.dump(out, f, indent=1)
    except OSError:
        return None
    return out


def backtest_summary(df):
    """One row per method. Gains are real points versus keeping the week-one roster ('no moves')
    and versus the moves the team really made ('your moves'), all scored with the same lineup rule."""
    out = {}
    hist = df["your_moves_pts"].notna()
    methods = [("no_moves", "No moves"), ("your_moves", "Your moves"), ("greedy", "Greedy"), ("combo", "Combination")]
    if df["milp_pts"].notna().any():
        methods.append(("milp", "Integer program"))
    if "daily_pts" in df and df["daily_pts"].notna().any():
        methods.append(("daily", "Daily re-planning"))
    for k, label in methods:
        d = df[hist] if k == "your_moves" else df
        pts = d[f"{k}_pts"]
        won = d[f"won_{k}"].astype(float)
        row = {"weeks": len(d), "avg_points": round(pts.mean(), 1) if len(d) else np.nan,
               "wins": int(won.sum()) if len(d) else 0}
        if k == "no_moves":
            row.update(avg_gain_vs_no_moves=0.0, avg_gain_vs_your_moves=round((df.loc[hist, "no_moves_pts"] - df.loc[hist, "your_moves_pts"]).mean(), 1) if hist.any() else np.nan,
                       moves_per_week=0.0, pts_per_move=np.nan)
        elif k == "your_moves":
            row.update(avg_gain_vs_no_moves=round(d["your_moves_vs_none"].mean(), 1) if len(d) else np.nan,
                       avg_gain_vs_your_moves=0.0 if len(d) else np.nan,
                       moves_per_week=round(d["your_moves"].mean(), 1) if len(d) else np.nan,
                       pts_per_move=round(d["your_moves_vs_none"].sum() / d["your_moves"].sum(), 1) if len(d) and d["your_moves"].sum() else np.nan)
        else:
            mv = d[f"{k}_moves"]
            row.update(avg_gain_vs_no_moves=round(d[f"{k}_gain_real"].mean(), 1),
                       avg_gain_vs_your_moves=round(d.loc[hist, f"{k}_vs_yours"].mean(), 1) if hist.any() else np.nan,
                       moves_per_week=round(mv.mean(), 1),
                       pts_per_move=round(d[f"{k}_gain_real"].sum() / mv.sum(), 1) if mv.sum() else np.nan,
                       predicted_gain=round(d[f"{k}_gain_pred"].mean(), 1) if f"{k}_gain_pred" in d else np.nan,
                       beat_your_moves=f"{int((d.loc[hist, f'{k}_vs_yours'] > 0).sum())} of {int(hist.sum())}")
        if k not in ("your_moves", "daily"):
            row["brier"] = round(float(((d[f"pred_win_{k}"] - won) ** 2).mean()), 3)
        out[k] = dict(method=label, **row)
    if "daily_pts" in df:
        out["daily_beats_milp"] = int((df["daily_pts"] > df["milp_pts"]).sum())
        out["milp_beats_daily"] = int((df["milp_pts"] > df["daily_pts"]).sum())
    out["milp_beats_greedy"] = int((df["milp_pts"] > df["greedy_pts"]).sum())
    out["milp_beats_combo"] = int((df["milp_pts"] > df["combo_pts"]).sum())
    out["combo_beats_greedy"] = int((df["combo_pts"] > df["greedy_pts"]).sum())
    out["greedy_beats_combo"] = int((df["greedy_pts"] > df["combo_pts"]).sum())
    out["ties"] = int((df["combo_pts"] == df["greedy_pts"]).sum())
    out["actual_wins"] = int(df["won_actual"].sum())
    out["avg_lineup_gap"] = round(df["lineup_gap"].mean(), 1) if df["lineup_gap"].notna().any() else np.nan
    return out


def _rosters_with(base_rosters, tid, my_entries):
    """Build a league roster dict where team `tid` holds `my_entries` and no other team duplicates those players."""
    my_ids = {e["id"] for e in my_entries}
    out = {t: [e for e in es if e["id"] not in my_ids] for t, es in base_rosters.items() if t != tid}
    out[tid] = list(my_entries)
    return out


def _sync_ir(bt, roster):
    """In carry-over replays, if an IR player is healthy/active, activate him (swapping with an OUT active
    player or dropping the lowest-ROS active player) so returning stars don't sit on IR all season."""
    for pid, e in list(roster.items()):
        if e["slot"] != 13:
            continue
        p = bt.P.get(pid)
        if not p:
            continue
        o = bt.get_override(p["name"])
        if o and o.get("back") and bt.date_to_sp(o["back"]) > bt.cur_sp:
            continue
        if p["inj"] != "ACTIVE":
            continue
        e["slot"] = 12
        active = [i for i, ent in roster.items() if ent["slot"] != 13 and i != pid]
        hurt = [i for i in active if bt.P.get(i) and bt.P[i]["inj"] in ("OUT", "INJURY_RESERVE")]
        if hurt:
            h = min(hurt, key=lambda i: bt.ros(i))
            roster[h]["slot"] = 13
        elif active:
            d = min(active, key=lambda i: bt.ros(i))
            del roster[d]


def run_carryover(M, weeks, teams, gain_ratio_by_week=None, log=print, solver=True):
    """Connected multi-week replay: each planner starts from week `weeks[0]`'s roster and lives with its
    own adds and drops week after week, compared against holding the initial roster all season and against
    each manager's real carried-over season. Also measures Drop Regret (later-week points above replacement
    scored by dropped players)."""
    valid_weeks = [w for w in weeks if w in M.history]
    if not valid_weeks or not solver:
        return None
    api, M.api = M.api, None
    bt = copy.deepcopy(M)
    M.api = api
    bt.cfg["keep"] = []
    waiver_days = int(bt.cfg.get("waiver_days", 2))
    day_team = {sp_: {t: {e["id"] for e in es} for t, es in r.items()}
                for days in bt.history_daily.values() for sp_, r in days.items()}
    w0 = valid_weeks[0]
    last_sp = max(bt.week_sps(valid_weeks[-1]))

    def taken(tid, pid, f, self_dropped):
        o = day_team.get(f)
        if o and any(pid in ids for t, ids in o.items() if t != tid):
            return True
        if pid in self_dropped and (f - self_dropped[pid]) < waiver_days:
            return True
        for d in range(f - waiver_days + 1, f + 1):
            a, b = day_team.get(d - 1), day_team.get(d)
            if a and b and any(pid in ids for ids in a.values()) and not any(pid in ids for ids in b.values()):
                return True
        return False

    hold_rosters = {tid: [e["id"] for e in bt.history[w0][tid] if e["slot"] != 13]
                    for tid in teams if tid in bt.history[w0]}
    milp_rosters = {tid: {e["id"]: dict(e) for e in bt.history[w0][tid]}
                    for tid in teams if tid in bt.history[w0]}
    daily_rosters = {tid: {e["id"]: dict(e) for e in bt.history[w0][tid]}
                     for tid in teams if tid in bt.history[w0]}
    daily_dropped = {tid: {} for tid in teams}  # pid -> sp dropped
    rows, drops_log = [], []
    log(f"Running carry-over season replay across weeks {valid_weeks}...")

    for w in valid_weeks:
        sps = bt.week_sps(w)
        sp0 = sps[0]
        bt.gain_ratio = (gain_ratio_by_week or {}).get(w, 1.0)
        # Baseline snapshot at start of week w for hold & real moves scoring
        bt.snapshot(sp0, bt.history[w])
        for tid in teams:
            if tid not in hold_rosters:
                continue
            act = bt.actual_result(tid, w)
            if not act:
                continue
            _, opp_act, opp = act
            # 1) Hold initial week-2 roster all season
            real_hold = bt.realized(tid, w, daily={sp: hold_rosters[tid] for sp in sps})
            # 2) Real human moves (naturally carried over)
            days = {sp: r[tid] for sp, r in bt.history_daily.get(w, {}).items() if tid in r}
            have_days = len(days) == len(sps)
            real_yours = bt.realized(tid, w, daily={sp: [e["id"] for e in es if e["slot"] != 13] for sp, es in days.items()}) \
                if have_days else np.nan
            hist_moves = np.nan
            if have_days:
                hist_moves, prev = 0, {e["id"] for e in bt.history[w][tid]}
                for sp in sorted(days):
                    cur_ids = {e["id"] for e in days[sp]}
                    for dp in (prev - cur_ids):
                        drops_log.append(("Your moves", tid, w, sp, dp, None))
                    hist_moves += len(cur_ids - prev)
                    prev = cur_ids

            # 3) Carry-over static MILP
            m_ros = milp_rosters[tid]
            bt.snapshot(sp0, _rosters_with(bt.history[w], tid, m_ros.values()))
            mark_waivers(bt, sp0, day_team, waiver_days)
            bt.me = tid
            bt.teams[tid]["acq"] = {}
            _sync_ir(bt, m_ros)
            bt.teams[tid]["roster"] = list(m_ros.values())
            bt.teams[tid]["roster_today"] = list(m_ros.values())
            q = bt.plan_milp(w, sims=False)
            pq, fail_q, n_q = realistic_plan(q["steps"], tid, day_team, waiver_days)
            real_milp = bt.realized(tid, w, pq)
            for sp_ in sps:
                for a_ in pq["adds"]:
                    if a_["from"] == sp_:
                        m_ros[a_["id"]] = {"id": a_["id"], "slot": 12}
                for d_ in pq["drops"]:
                    if d_["from"] == sp_:
                        if d_["id"] in m_ros:
                            del m_ros[d_["id"]]
                        drops_log.append(("Integer program (carry-over)", tid, w, sp_, d_["id"], None))

            # 4) Carry-over Daily re-planning
            d_ros = daily_rosters[tid]
            d_drop = daily_dropped[tid]
            daily_active, n_d, fail_d = {}, 0, 0
            for d in sps:
                prev_r = bt.history[w] if d == sps[0] else bt.history_daily[w].get(d - 1, bt.history[w])
                bt.snapshot(d, _rosters_with(prev_r, tid, d_ros.values()))
                mark_waivers(bt, d - 1, day_team, waiver_days)
                for pid_, dsp_ in list(d_drop.items()):
                    if (d - dsp_) < waiver_days and pid_ in bt.P:
                        bt.P[pid_]["waivers"] = True
                if d == sps[0]:
                    _sync_ir(bt, d_ros)
                    bt.teams[tid]["roster"] = list(d_ros.values())
                    bt.teams[tid]["roster_today"] = list(d_ros.values())
                bt.me = tid
                bt.teams[tid]["acq"] = {str(w): n_d}
                res = bt.plan_milp(w, sims=False)
                for st in res["steps"]:
                    if st["from"] != d:
                        continue
                    aid, did = st["add"], st.get("drop")
                    if taken(tid, aid, d, d_drop):
                        fail_d += 1
                        continue
                    if did in d_ros:
                        del d_ros[did]
                        d_drop[did] = d
                        drops_log.append(("Daily re-planning (carry-over)", tid, w, d, did, aid))
                    d_ros[aid] = {"id": aid, "slot": 12}
                    n_d += 1
                daily_active[d] = [i for i, ent in d_ros.items() if ent["slot"] != 13]
            bt.snapshot(sp0, _rosters_with(bt.history[w], tid, d_ros.values()))
            real_daily = bt.realized(tid, w, daily=daily_active)

            rows.append({
                "week": w, "team": bt.teams[tid]["name"], "opp_actual": round(opp_act, 1),
                "hold_pts": round(real_hold, 1), "yours_pts": round(real_yours, 1),
                "milp_pts": round(real_milp, 1), "daily_pts": round(real_daily, 1),
                "yours_moves": hist_moves, "milp_moves": n_q, "daily_moves": n_d,
                "milp_failed": fail_q, "daily_failed": fail_d,
                "won_hold": real_hold > opp_act, "won_yours": (real_yours > opp_act) if have_days else np.nan,
                "won_milp": real_milp > opp_act, "won_daily": real_daily > opp_act,
            })
        # restore clean snapshot for next loop iteration
        bt.snapshot(sp0, bt.history[w])

    cdf = pd.DataFrame(rows)
    if cdf.empty:
        return None

    # Compute Drop Regret: later-week points above replacement scored by dropped players
    repl_ref = float(M.repl)
    drop_rows = []
    for method, tid, w_drop, drop_sp, drop_id, _ in drops_log:
        p = M.P.get(drop_id)
        if not p:
            continue
        later = [l["pts"] for s_, l in p["all_logs"].items() if drop_sp < s_ <= last_sp and l["min"] > 0]
        if not later:
            regret = 0.0
            ppg = 0.0
        else:
            ppg = float(np.mean(later))
            regret = max(0.0, float(sum(later) - len(later) * repl_ref))
        drop_rows.append({"method": method, "team": M.teams[tid]["name"], "week_dropped": w_drop,
                          "player": p["name"], "later_games": len(later), "later_ppg": round(ppg, 1),
                          "regret_pts_above_repl": round(regret, 1)})
    ddf = pd.DataFrame(drop_rows)
    n_tw = len(cdf)
    regret_by = (ddf.groupby("method")["regret_pts_above_repl"].sum() / n_tw).to_dict() if len(ddf) else {}

    srows = []
    for key, lab in (("hold", "Hold week-2 roster"), ("yours", "Your actual season"),
                     ("milp", "Integer program (carry-over)"), ("daily", "Daily re-planning (carry-over)")):
        pts = cdf[f"{key}_pts"]
        won = cdf[f"won_{key}"].astype(float)
        mv = cdf[f"{key}_moves"].mean() if f"{key}_moves" in cdf else 0.0
        tot_mv = cdf[f"{key}_moves"].sum() if f"{key}_moves" in cdf else 0.0
        gain_hold = (pts - cdf["hold_pts"]).mean()
        gain_yours = (pts - cdf["yours_pts"]).mean()
        srows.append({
            "method": lab, "team_weeks": n_tw, "avg_points": round(float(pts.mean()), 1),
            "wins": int(won.sum()), "avg_gain_vs_hold": round(float(gain_hold), 1),
            "avg_gain_vs_yours": round(float(gain_yours), 1),
            "moves_per_week": round(float(mv), 1),
            "pts_per_move": round(float((pts - cdf["hold_pts"]).sum() / tot_mv), 1) if tot_mv else np.nan,
            "drop_regret_per_wk": round(float(regret_by.get(lab if key != "yours" else "Your moves", 0.0)), 1),
        })
    worst = ddf[ddf["regret_pts_above_repl"] > 0].sort_values("regret_pts_above_repl", ascending=False).head(15) \
        if len(ddf) else pd.DataFrame()
    return {"summary": pd.DataFrame(srows), "weekly": cdf, "drops": ddf, "worst_drops": worst,
            "weeks": valid_weeks, "repl_ref": repl_ref}


def carryover_html(co):
    if not co:
        return ""
    head = "<h2>Carry-over season replay (living with your drops)</h2>"
    note = (f"<p>Unlike the single-week reset table above, each carry-over planner starts from the real week {co['weeks'][0]} "
            f"roster and keeps the exact roster left by its own adds and drops through week {co['weeks'][-1]} "
            f"(with returning IR players auto-activated). <b>Drop regret / week</b> = average total points above "
            f"replacement ({co['repl_ref']:.1f}) scored in later backtest weeks by players that method dropped—"
            f"high regret exposes planners winning one week by mortgaging future weeks.</p>")
    parts = [head, note, tbl(co["summary"])]
    if len(co["worst_drops"]):
        parts.append("<h3>Most costly drops across carry-over weeks</h3>" + tbl(co["worst_drops"], scroll=True))
    return "".join(parts)


def csv_link(df, filename, text):
    """A link that downloads df as a CSV straight from the HTML file (no separate file on disk)."""
    b64 = base64.b64encode(df.to_csv(index=False).encode()).decode()
    return f"<a download='{filename}' href='data:text/csv;base64,{b64}'>{text}</a>"


# Fonts with Chinese/Japanese/Korean characters, by where operating systems keep them.
_CJK_FONT_FILES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",                # macOS
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",  # Windows
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",    # Linux
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]
_FONTS_READY = []


def _setup_fonts():
    """Let charts show team names in any language. The chart library doesn't find the system's
    Chinese fonts on its own, and it only switches fonts character by character between the fonts
    named in font.family, so the fonts are loaded from their files and named there."""
    if _FONTS_READY:
        return
    import matplotlib
    from matplotlib import font_manager
    names = []
    for path in _CJK_FONT_FILES:
        if len(names) >= 2:
            break
        if not os.path.exists(path):
            continue
        try:
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            if name not in names:
                names.append(name)
        except Exception:  # noqa: BLE001
            continue
    fam = matplotlib.rcParams["font.family"]
    fam = [fam] if isinstance(fam, str) else list(fam)
    matplotlib.rcParams["font.family"] = ["DejaVu Sans"] + names + [f for f in fam if f not in ["DejaVu Sans"] + names]
    _FONTS_READY.append(True)


def auto_width(n, per=0.34, lo=7.5, hi=15.0):
    """Chart width in inches that grows with the number of bars."""
    return max(lo, min(hi, 1.5 + per * n))


def spaced_ticks(ax, fig, x, labels, per_label_in=0.3, fontsize=8):
    """Label as many bars as fit without overlapping (labels tilted 45 degrees), evenly spaced."""
    fit = max(1, int(fig.get_size_inches()[0] * 0.85 / per_label_in))
    step = max(1, -(-len(labels) // fit))  # ceiling division
    ax.set_xticks(list(x)[::step], list(labels)[::step], rotation=45, ha="right", fontsize=fontsize)
    ax.set_xlim(-0.6, len(labels) - 0.4)


def img_tag(fig_b64, fig):
    """Show a chart at its natural size, shrinking only to fit the page."""
    px = int(min(1200, fig.get_size_inches()[0] * 100))
    return f"<img src='data:image/png;base64,{fig_b64}' style='width:{px}px;max-width:100%'>"


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def matchup_outputs(M, w, plan_me, outdir, tag):
    import matplotlib
    matplotlib.use("Agg")
    _setup_fonts()
    import matplotlib.pyplot as plt

    s = M.simulate(w, plan_me, keep_players=True)
    opp_name = M.teams[s["opp"]]["name"]
    sims = pd.DataFrame({"sim": np.arange(len(s["me"])) + 1, "you": s["me"].round(1),
                         "opponent": s["op"].round(1), "margin": s["margin"].round(1)})
    for sp, a, b in s["days"]:
        if a.any() or b.any():
            sims[f"you {M.label(sp)}"] = a.round(1)
            sims[f"opp {M.label(sp)}"] = b.round(1)

    lv = s.get("live") or {}
    day_rows = []
    for sp in s["sps"]:
        dm, do = M.day_list(M.me, sp, plan_me), M.day_list(s["opp"], sp, s.get("plan_op"))
        lm = lv.get("me", []) if sp == M.cur_sp else []
        lo = lv.get("op", []) if sp == M.cur_sp else []
        if not dm[0] and not do[0] and not lm and not lo:
            continue
        em, gm = M.day_exp(dm)
        eo, go = M.day_exp(do)
        row = {"day": M.label(sp), "your_players": len(dm[0]) + len(lm), "your_lineup_slots": dm[1] + len(lm),
               "your_exp_games": round(gm + sum(x["p"] for x in lm), 1),
               "your_exp_pts": round(em + sum(x["p"] * x["m"] for x in lm)),
               "opp_players": len(do[0]) + len(lo), "opp_exp_games": round(go + sum(x["p"] for x in lo), 1),
               "opp_exp_pts": round(eo + sum(x["p"] * x["m"] for x in lo))}
        if lv.get("me") or lv.get("op"):
            row["note"] = "includes the rest of games in progress" if sp == M.cur_sp else ""
        day_rows.append(row)
    days = pd.DataFrame(day_rows)

    pl = []
    for pid, arr in s["player_pts"].items():
        pl.append({"player": M.P[pid]["name"], "mean": round(arr.mean(), 1),
                   "p10": round(np.percentile(arr, 10), 1), "p90": round(np.percentile(arr, 90), 1)})
    players = pd.DataFrame(pl).sort_values("mean", ascending=False) if pl else pd.DataFrame()

    mg = s["margin"]
    summary = {"week": w, "opponent": opp_name, "current": f"{s['cur'][0]:.0f} - {s['cur'][1]:.0f}",
               "proj_you": round(s["me"].mean()), "proj_opp": round(s["op"].mean()),
               "margin_mean": round(mg.mean()), "margin_sd": round(mg.std()),
               "margin_p10": round(np.percentile(mg, 10)), "margin_p90": round(np.percentile(mg, 90)),
               "win_pct": round(s["win"] * 100, 1), "moves_used": M.teams[M.me]["acq"].get(str(w), 0),
               "move_limit": M.move_limit(w), "opp_stream": round(s.get("opp_stream", 0))}
    n_in = len({M.P[x["id"]]["team"] for side in ("me", "op") for x in lv.get(side, [])})
    if n_in:
        summary["live_left"] = (f"+{sum(x['p'] * x['m'] for x in lv['me']):.0f} you, "
                                f"+{sum(x['p'] * x['m'] for x in lv['op']):.0f} opp")
        summary["live_players"] = f"{len(lv['me'])} yours, {len(lv['op'])} theirs"
        live_rows = []
        for side, who in (("me", "you"), ("op", "opponent")):
            for x in lv[side]:
                live_rows.append({"team": who, "player": M.P[x["id"]]["name"], "game": x["detail"],
                                  "min_so_far": x["min"], "pts_so_far": round(x["so_far"], 1),
                                  "exp_pts_still_to_come": round(x["p"] * x["m"], 1),
                                  "exp_final": round(x["so_far"] + x["p"] * x["m"], 1)})
        summary["live_table"] = pd.DataFrame(live_rows)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hist(mg, bins=60, color="#5B8DEF", alpha=0.9)
    ax.axvline(0, color="#222", lw=1)
    ax.set_title(f"Week {w} vs {opp_name}: final margin over {len(mg):,} simulations (win {s['win'] * 100:.0f}%)")
    ax.set_xlabel("Your points minus opponent's points")
    ax.set_ylabel("Simulations")
    for sp in ax.spines.values():
        sp.set_visible(False)
    hist_b64 = fig_to_b64(fig)
    plt.close(fig)

    def day_bars(labels, you, opp, title, you_extra=None, opp_extra=None):
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        x = np.arange(len(labels))
        ax.bar(x - 0.2, you, 0.4, label="You", color="#5B8DEF")
        ax.bar(x + 0.2, opp, 0.4, label="Opponent", color="#F28B50")
        if you_extra is not None:  # stacked: scored (solid) + still to come (light)
            ax.bar(x - 0.2, you_extra, 0.4, bottom=you, label="You, still to come", color="#5B8DEF", alpha=0.35)
            ax.bar(x + 0.2, opp_extra, 0.4, bottom=opp, label="Opponent, still to come", color="#F28B50", alpha=0.35)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        for sp in ax.spines.values():
            sp.set_visible(False)
        out = fig_to_b64(fig)
        plt.close(fig)
        return out

    bar_b64 = None
    if len(days):
        bar_b64 = day_bars(list(days["day"]), days["your_exp_pts"], days["opp_exp_pts"],
                           "Expected points still to come, by day" + (" (today includes games in progress)"
                                                                       if (lv.get("me") or lv.get("op")) else ""))
    # points scored so far, and scored + still to come, for the whole week
    scored = M.scored_by_day(w)
    if scored:
        today_lbl = lambda sp: M.label(sp) + (" (so far)" if sp == M.cur_sp else "")
        ds = pd.DataFrame([{"day": today_lbl(sp), "you": round(a), "opponent": round(b), "difference": round(a - b)}
                           for sp, (a, b) in scored.items()])
        tot = ds[["you", "opponent", "difference"]].sum()
        ds = pd.concat([ds, pd.DataFrame([{"day": "Total so far", **{k: int(v) for k, v in tot.items()}}])], ignore_index=True)
        rem = {r["day"]: r for r in day_rows}
        rows_t = []
        for sp in M.week_sps(w):
            a, b = scored.get(sp, (0.0, 0.0))
            r = rem.get(M.label(sp))
            ea, eb = (r["your_exp_pts"], r["opp_exp_pts"]) if r else (0, 0)
            if sp > M.cur_sp and not r:
                continue
            rows_t.append({"day": M.label(sp), "you_scored": round(a), "you_still_to_come": round(ea),
                           "you_total": round(a + ea), "opp_scored": round(b), "opp_still_to_come": round(eb),
                           "opp_total": round(b + eb), "margin": round(a + ea - b - eb)})
        dt_ = pd.DataFrame(rows_t)
        tt = dt_.drop(columns=["day"]).sum()
        dt_ = pd.concat([dt_, pd.DataFrame([{"day": "Week", **{k: int(v) for k, v in tt.items()}}])], ignore_index=True)
        body = ds[ds["day"] != "Total so far"]
        summary["days_scored"] = ds
        summary["bars_scored"] = day_bars(list(body["day"]), body["you"], body["opponent"],
                                          "Points scored so far, by day" + (" (today is live)" if M.cur_sp in scored else ""))
        summary["days_total"] = dt_
        bt = dt_[dt_["day"] != "Week"]
        summary["bars_total"] = day_bars(list(bt["day"]), bt["you_scored"], bt["opp_scored"],
                                         "Scored so far + expected still to come, by day",
                                         bt["you_still_to_come"], bt["opp_still_to_come"])
    return summary, days, players, sims, hist_b64, bar_b64


def days_block(summ, days, bars):
    """Three views of the week by day: scored so far, still to come, and both together (charts + tables)."""
    img = lambda b: f"<img src='data:image/png;base64,{b}' style='width:750px;max-width:100%'>" if b else ""
    out = "<h3>Days</h3>"
    if summ.get("bars_scored"):
        out += "<h4>Scored so far</h4>" + img(summ["bars_scored"]) + tbl(summ["days_scored"])
    out += "<h4>Expected still to come</h4>" + img(bars) + (tbl(days) if len(days) else "<p>No games left.</p>")
    if summ.get("bars_total"):
        out += "<h4>Scored + still to come</h4>" + img(summ["bars_total"]) + tbl(summ["days_total"])
    return out


def moves_df(M, res):
    rows = []
    for r in res["ranked"]:
        c, d = M.P[r["add"]], M.P[r["drop"]]
        rows.append({"add": c["name"], "add_team": c["abbr"], "add_proj": round(c["mean"], 1), "add_sd": round(c["sd"], 1),
                     "drop": d["name"], "drop_after": M.label(r["from"] - 1) if r["from"] > M.cur_sp else "now",
                     "exp_gain_pts": round(r["gain"], 1),
                     "win_pct": None if np.isnan(r["win"]) else round(r["win"] * 100, 1),
                     "long_term_cost_pts": round(r["ltc"]), "worth_it": r["worth_it"]})
    return pd.DataFrame(rows)


TABLE_JS = r"""
<script>
(function () {
  function num(v) {
    v = v.trim().replace(/[%,+]/g, "");
    if (v === "" || isNaN(v)) return null;
    return parseFloat(v);
  }
  // Filter syntax: text = contains; numbers also accept >30, <5, >=2, <=-1, 20-35, =3
  function matches(cell, f) {
    f = f.trim();
    if (!f) return true;
    var m, x = num(cell);
    if ((m = f.match(/^(>=|<=|>|<|=)\s*(-?[\d.]+)$/)) && x !== null) {
      var y = parseFloat(m[2]);
      return m[1] === ">" ? x > y : m[1] === "<" ? x < y : m[1] === ">=" ? x >= y : m[1] === "<=" ? x <= y : x === y;
    }
    if ((m = f.match(/^(-?[\d.]+)\s*(?:-|to)\s*(-?[\d.]+)$/)) && x !== null) {
      return x >= parseFloat(m[1]) && x <= parseFloat(m[2]);
    }
    if (f[0] === "!") return cell.toLowerCase().indexOf(f.slice(1).toLowerCase()) === -1;
    return cell.toLowerCase().indexOf(f.toLowerCase()) !== -1;
  }
  function initAll() { document.querySelectorAll("table.dt:not([data-init])").forEach(function (t) {
    t.setAttribute("data-init", "1");
    var head = t.tHead.rows[0], body = t.tBodies[0];
    if (!body) return;
    var rows = Array.prototype.slice.call(body.rows), n = head.cells.length;
    rows.forEach(function (r) { Array.prototype.forEach.call(r.cells, function (c) { if (c.textContent.length > 45) c.className = "long"; }); });
    var count = document.createElement("div");
    count.className = "count";
    var anchor = t.closest(".scroll") || t;
    anchor.parentNode.insertBefore(count, anchor);
    var fr = t.tHead.insertRow(-1), inputs = [];
    fr.className = "filters";
    for (var i = 0; i < n; i++) {
      var c = document.createElement("th"), inp = document.createElement("input");
      inp.placeholder = "filter";
      inp.title = "Text: contains (start with ! to exclude). Numbers: >30, <5, >=2, 20-35";
      inp.addEventListener("input", apply);
      c.appendChild(inp); fr.appendChild(c); inputs.push(inp);
    }
    function apply() {
      var shown = 0;
      rows.forEach(function (r) {
        var ok = inputs.every(function (inp, i) { return matches(r.cells[i] ? r.cells[i].textContent : "", inp.value); });
        r.style.display = ok ? "" : "none";
        if (ok) shown++;
      });
      count.textContent = rows.length > 8 ? (shown === rows.length ? rows.length + " rows" : shown + " of " + rows.length + " rows") +
        " · click a column name to sort · type in the boxes to filter" : "";
    }
    var sortCol = -1, asc = true;
    Array.prototype.forEach.call(head.cells, function (th, i) {
      th.className = "sortable";
      var allNum = rows.every(function (r) { var v = r.cells[i] ? r.cells[i].textContent.trim() : ""; return v === "" || num(v) !== null; });
      th.addEventListener("click", function () {
        // first click: numbers biggest first, text A to Z; clicking again flips it
        asc = sortCol === i ? !asc : !allNum;
        sortCol = i;
        rows.sort(function (a, b) {
          var x = a.cells[i] ? a.cells[i].textContent.trim() : "", y = b.cells[i] ? b.cells[i].textContent.trim() : "";
          if (allNum) {
            var nx = num(x), ny = num(y);
            if (nx === null) return 1; if (ny === null) return -1;
            return asc ? nx - ny : ny - nx;
          }
          return asc ? x.localeCompare(y) : y.localeCompare(x);
        });
        rows.forEach(function (r) { body.appendChild(r); });
        Array.prototype.forEach.call(head.cells, function (h) { h.removeAttribute("data-dir"); });
        th.dataset.dir = asc ? "asc" : "desc";
      });
    });
    apply();
  }); }
  window.fmInitTables = initAll;
  initAll();
})();
</script>
"""


def kpi_row(items):
    return "<div class='kpi'>" + "".join(f"<div>{k}<b>{v}</b></div>" for k, v in items) + "</div>"


def player_stats_summary(M, p):
    """Build complete current, recent, historical, projected, schedule, and game-log stats for player `p`."""
    played = p["played"]
    n = len(played)
    logs = p["logs"]
    adj_pts = p.get("adj_pts") or {s: logs[s]["pts"] for s in played}
    opp_team = getattr(M, "opp_team", {}) or {}

    def _agg_games(sps, label):
        if not sps:
            return None
        cnt = len(sps)
        fpts = sum(logs[s]["pts"] for s in sps) / cnt
        ladj = sum(adj_pts.get(s, logs[s]["pts"]) for s in sps) / cnt
        boxes = [logs[s].get("box") for s in sps]
        if all(b is not None for b in boxes):
            tot = np.sum(boxes, axis=0)
            mins = tot[12] / cnt
            fg_p = (100.0 * tot[6] / tot[7]) if tot[7] > 0 else np.nan
            tp_p = (100.0 * tot[8] / tot[9]) if tot[9] > 0 else np.nan
            ft_p = (100.0 * tot[10] / tot[11]) if tot[11] > 0 else np.nan
            return {
                "split": label, "gp": cnt, "min": round(mins, 1),
                "fpts": round(fpts, 1), "luck_adj": round(ladj, 1),
                "pts": round(tot[0] / cnt, 1), "reb": round(tot[1] / cnt, 1), "ast": round(tot[2] / cnt, 1),
                "stl": round(tot[3] / cnt, 1), "blk": round(tot[4] / cnt, 1), "to": round(tot[5] / cnt, 1),
                "fg": f"{tot[6] / cnt:.1f}/{tot[7] / cnt:.1f}", "fg_pct": round(fg_p, 1) if not np.isnan(fg_p) else None,
                "3pt": f"{tot[8] / cnt:.1f}/{tot[9] / cnt:.1f}", "3p_pct": round(tp_p, 1) if not np.isnan(tp_p) else None,
                "ft": f"{tot[10] / cnt:.1f}/{tot[11] / cnt:.1f}", "ft_pct": round(ft_p, 1) if not np.isnan(ft_p) else None,
                "fpts_min": round(fpts / max(1.0, mins), 2),
            }
        mins = sum(logs[s]["min"] for s in sps) / cnt
        return {"split": label, "gp": cnt, "min": round(mins, 1), "fpts": round(fpts, 1),
                "luck_adj": round(ladj, 1), "fpts_min": round(fpts / max(1.0, mins), 2)}

    def _agg_box_tot(box, fpts_avg, label, ladj=None):
        if not box or box[13] <= 0:
            return None
        gp = int(round(box[13]))
        mins = box[12] / gp
        fg_p = (100.0 * box[6] / box[7]) if box[7] > 0 else np.nan
        tp_p = (100.0 * box[8] / box[9]) if box[9] > 0 else np.nan
        ft_p = (100.0 * box[10] / box[11]) if box[11] > 0 else np.nan
        fp = float(fpts_avg) if fpts_avg is not None else np.nan
        return {
            "split": label, "gp": gp, "min": round(mins, 1),
            "fpts": round(fp, 1) if not np.isnan(fp) else None,
            "luck_adj": round(float(ladj), 1) if ladj is not None else None,
            "pts": round(box[0] / gp, 1), "reb": round(box[1] / gp, 1), "ast": round(box[2] / gp, 1),
            "stl": round(box[3] / gp, 1), "blk": round(box[4] / gp, 1), "to": round(box[5] / gp, 1),
            "fg": f"{box[6] / gp:.1f}/{box[7] / gp:.1f}", "fg_pct": round(fg_p, 1) if not np.isnan(fg_p) else None,
            "3pt": f"{box[8] / gp:.1f}/{box[9] / gp:.1f}", "3p_pct": round(tp_p, 1) if not np.isnan(tp_p) else None,
            "ft": f"{box[10] / gp:.1f}/{box[11] / gp:.1f}", "ft_pct": round(ft_p, 1) if not np.isnan(ft_p) else None,
            "fpts_min": round(fp / max(1.0, mins), 2) if not np.isnan(fp) else None,
        }

    # Projected minutes (matching decoupled minutes-trend in bayes_projection, excluding recovered injury exits)
    ex_set = set(p.get("injury_exits") or ())
    played_clean = [s for s in played if s not in ex_set] if ex_set else played
    proj_min = p["avg_min"]
    last4_min = None
    if len(played_clean) >= 3:
        m_arr = np.array([logs[s]["min"] for s in played_clean], dtype=float)
        wm = _wts(len(played_clean), MIN_HALF_LIFE)
        Wm = float(wm.sum())
        weff_m = float(Wm * Wm / (wm @ wm))
        proj_min = max(0.0, float(p["avg_min"] + (weff_m / (weff_m + MIN_RECENCY_SHRINK)) * (float((wm @ m_arr) / Wm) - p["avg_min"])))
        last4_min = float(np.mean(m_arr[-min(4, len(played_clean)):]))

    # Projected per-game stat line (boxscore scaled to projected minutes + true shooting percentages)
    proj_row = {"split": "Model Projected", "gp": "—", "min": round(proj_min, 1),
                "fpts": round(p["mean"], 1), "luck_adj": round(p["mean"], 1)}
    b_cur = p.get("box_season")
    b_lst = p.get("box_last")
    if b_cur and b_cur[12] > 0 and proj_min > 0:
        # Blend this season and last season per-minute counting rates (light prior k=6g on last season)
        tot_m = b_cur[12]
        w_l = min(6.0, float(b_lst[13])) * (b_lst[12] / b_lst[13]) if (b_lst and b_lst[13] >= 10 and b_lst[12] > 0) else 0.0
        scale = proj_min / (tot_m + w_l)
        def _rate(idx):
            return (b_cur[idx] + (w_l / b_lst[12] * b_lst[idx] if w_l > 0 else 0.0)) * scale
        fga, tpa, fta = _rate(7), _rate(9), _rate(11)
        tot_sh = tuple(b_cur[i] for i in (6, 7, 8, 9, 10, 11))
        pc = true_pcts(tot_sh, p.get("last_sh"))
        twopa = max(0.0, fga - tpa)
        tpm = tpa * pc[1]
        fgm = twopa * pc[0] + tpm
        ftm = fta * pc[2]
        pts_nba = 2.0 * twopa * pc[0] + 3.0 * tpm + ftm
        proj_row.update({
            "pts": round(pts_nba, 1), "reb": round(_rate(1), 1), "ast": round(_rate(2), 1),
            "stl": round(_rate(3), 1), "blk": round(_rate(4), 1), "to": round(_rate(5), 1),
            "fg": f"{fgm:.1f}/{fga:.1f}", "fg_pct": round(100.0 * fgm / fga, 1) if fga > 0 else None,
            "3pt": f"{tpm:.1f}/{tpa:.1f}", "3p_pct": round(100.0 * tpm / tpa, 1) if tpa > 0 else None,
            "ft": f"{ftm:.1f}/{fta:.1f}", "ft_pct": round(100.0 * ftm / fta, 1) if fta > 0 else None,
        })
    proj_row["fpts_min"] = round(p["mean"] / max(1.0, proj_min), 2) if proj_min > 0 else None

    splits = [proj_row]
    for k_g, lbl in ((3, "Last 3 games"), (5, "Last 5 games"), (10, "Last 10 games")):
        if n >= k_g:
            r = _agg_games(played[-k_g:], lbl)
            if r:
                splits.append(r)
    cur_r = _agg_games(played, f"This season ({M.cfg['season']})") if n else _agg_box_tot(b_cur, p.get("season_avg"), f"This season ({M.cfg['season']})")
    if cur_r:
        splits.append(cur_r)
    lst_r = _agg_box_tot(b_lst, p.get("last_avg"), f"Last season ({M.cfg['season'] - 1})", ladj=p.get("last_adj"))
    if lst_r:
        splits.append(lst_r)
    splits_df = pd.DataFrame(splits)

    # Playoff & remaining games (dynamic playoff rounds matching M.playoff_sps() & trade())
    pr = M.player_ros_profile(p["id"], playoff_weight=1.5)
    rounds = M.playoff_rounds()
    t_games = M.games.get(p["team"], ())
    rem_g = pr["games_left"]
    r_counts = [sum(1 for sp in sps if sp in t_games) for _, sps in rounds]
    g_r1 = r_counts[0] if len(r_counts) >= 1 else 0
    g_r2 = r_counts[1] if len(r_counts) >= 2 else 0
    ros_pg = pr["ros_per_game"]
    reg_excess = pr["reg_value"]
    po_excess = pr["value"]
    plays_pct = pr["plays_pct"]

    # Next 14 days schedule
    sched_rows = []
    for s_ in range(M.cur_sp, M.cur_sp + 14):
        if s_ not in t_games:
            continue
        opp_id = opp_team.get((p["team"], s_))
        opp_ab = M.abbr.get(opp_id, "") if opp_id else ""
        b2b = "Yes" if (s_ - 1) in t_games else ""
        dm = M.day_mean(p, s_)
        pp = M.p_play(p, s_)
        # Teammate notes active on this day
        notes = []
        for t in p["tm"]:
            q = M.P[t["q"]]
            pq = M.p_play(q, s_)
            if t["n_without"] < 3 and pq > TM_PRIOR_MIN_P:
                continue
            d_ap = t["delta"] * ((1 - pq) - t["frac_wo"])
            if abs(d_ap) >= 0.8:
                notes.append(f"{t['name']} ({M.display_status(q)}): {d_ap:+.1f}")
        rf = M.return_factor(p, s_)
        if rf < 0.98:
            notes.append(f"return ramp ×{rf:.2f}")
        sched_rows.append({
            "day": M.label(s_), "opp": opp_ab, "b2b": b2b,
            "chance_plays_pct": round(pp * 100), "projected_fpts": round(dm, 1),
            "vs_base": round(dm - p["mean"], 1), "context": "; ".join(notes),
        })
    sched_df = pd.DataFrame(sched_rows)

    # Full game log (most recent first)
    gl_rows = []
    for s_ in reversed(played):
        lg = logs[s_]
        opp_id = opp_team.get((p["team"], s_))
        opp_ab = M.abbr.get(opp_id, "") if opp_id else ""
        b = lg.get("box")
        m_ = lg["min"]
        row = {
            "date": M.label(s_), "opp": opp_ab, "min": int(round(m_)),
            "fpts": round(lg["pts"], 1), "luck_adj": round(adj_pts.get(s_, lg["pts"]), 1),
        }
        if b is not None:
            row.update({
                "pts": int(round(b[0])), "reb": int(round(b[1])), "ast": int(round(b[2])),
                "stl": int(round(b[3])), "blk": int(round(b[4])), "to": int(round(b[5])),
                "fg": f"{int(round(b[6]))}/{int(round(b[7]))}",
                "3pt": f"{int(round(b[8]))}/{int(round(b[9]))}",
                "ft": f"{int(round(b[10]))}/{int(round(b[11]))}",
            })
        row["fpts_min"] = round(lg["pts"] / max(1.0, m_), 2)
        gl_rows.append(row)
    gamelog_df = pd.DataFrame(gl_rows)

    # Projection breakdown table
    psd_ = p.get("pred_sd", p["sd"])
    nxt_sp = next((s_ for s_ in range(M.cur_sp, M.cur_sp + 14) if s_ in t_games), None)
    nxt_proj = M.day_mean(p, nxt_sp) if nxt_sp is not None else p["mean"]
    bd_rows = [
        {"component": "Model base projection", "value": f"{p['mean']:.1f} ± {p.get('mean_se', 0.0):.1f} SE",
         "detail": f"Game SD ±{p['sd']:.1f} · 80% single-game range: {max(0, p['mean'] - 1.2816 * psd_):.0f} – {p['mean'] + 1.2816 * psd_:.0f}"},
        {"component": "This season actual / luck-adj",
         "value": f"{(p['season_avg'] or 0):.1f} raw ({p.get('shot_adj', 0):+.1f} luck adj)",
         "detail": f"{n} games played · {p['ppm']:.2f} luck-adj FPTS/min"
                   + (f" · {len(ex_set)} recovered injury exit(s) excluded from mean: "
                      + ", ".join(f"{M.label(s_)} ({int(logs[s_]['min'])}m)" for s_ in sorted(ex_set)) if ex_set else "")},
        {"component": "Last season prior",
         "value": f"{p['last_avg']:.1f} -> {p['last_adj']:.1f}" if (p.get("last_avg") is not None and p.get("last_gp", 0) >= 10) else "No qualifying prior (<10g)",
         "detail": f"{int(p.get('last_gp', 0))} games last season" + (f" · age {p['age']}" if p.get("age") else "")},
        {"component": "Minutes trend",
         "value": f"{p['avg_min']:.1f} avg -> {last4_min:.1f} last 4g -> {proj_min:.1f} proj" if last4_min is not None else f"{p['avg_min']:.1f} min/g",
         "detail": "Fast half-life (4g) on minutes; heavy shrinkage (35g) on per-minute efficiency"},
        {"component": "Next game projection",
         "value": f"{nxt_proj:.1f} ({nxt_proj - p['mean']:+.1f} vs base)" if nxt_sp is not None else "No game in next 14 days",
         "detail": M.label(nxt_sp) if nxt_sp is not None else ""},
        {"component": "Rest-of-season value",
         "value": f"{ros_pg:+.2f}/g above {M.repl:.1f} repl",
         "detail": f"{rem_g} games left (Playoffs: {g_r1}g R1 + {g_r2}g R2) · Reg excess {reg_excess:.0f} · Playoff-wt {po_excess:.0f} · "
                   f"ROS base {pr['proj_ros']:.1f} (next 3w {pr['proj_near']:.1f} -> playoffs {pr['proj_playoff']:.1f})"},
        {"component": "Availability",
         "value": f"{plays_pct * 100:.1f}% expected",
         "detail": f"Status: {M.display_status(p)} · Missed rate: {p['miss_rate'] * 100:.1f}%" + (f" · Current miss streak: {p['out_streak']}" if p.get("out_streak") else "")},
    ]
    breakdown_df = pd.DataFrame(bd_rows)

    return {
        "splits": splits_df, "breakdown": breakdown_df, "schedule": sched_df, "gamelog": gamelog_df,
        "proj_min": proj_min, "last4_min": last4_min, "rem_g": rem_g, "g_r1": g_r1, "g_r2": g_r2,
        "reg_excess": reg_excess, "po_excess": po_excess, "plays_pct": plays_pct, "ros_profile": pr,
    }


def player_proj_history(M, p):
    """Strictly causal pre-game base projection before each played game this season (no lookahead).
    Uses only games 0..j-1 (plus last-season age-adjusted prior and recovered injury-exit filter) to show
    how the model's projection evolved game by game."""
    played = p["played"]
    n = len(played)
    if n == 0:
        return []
    H = M.cfg["recency_half_life_games"]
    k = M.cfg["prior_weight_games"]
    k0 = getattr(M, "shrink_k", 0)
    ch = getattr(M, "proj_choice", "points")
    pts_raw = np.array([p["logs"][s]["pts"] for s in played], dtype=float)
    mins_all = np.array([p["logs"][s]["min"] for s in played], dtype=float)
    S = np.array([p["logs"][s].get("sh", (0,) * 6) for s in played], dtype=float)
    has_last = p.get("last_avg") is not None and p.get("last_gp", 0) >= 10
    lgp = p["last_gp"] if has_last else 0
    tg = M.games.get(p["team"], ())
    hist = []
    for j in range(n):
        if j == 0:
            la0 = p.get("last_adj") if has_last else None
            m0 = float(la0) if la0 is not None else float(M.repl)
            hist.append(m0)
            continue
        pts_j, la_j = adjusted_inputs(M, p, S, pts_raw, j)
        mins_j = mins_all[:j]
        pl_j = played[:j]
        ex = injury_exit_mask(pl_j, mins_j, tg, played[j]) if j >= 4 else np.zeros(j, dtype=bool)
        keep = ~ex
        use_clean = bool(ex.any()) and int(keep.sum()) >= 3
        pf = pts_j[keep] if use_clean else pts_j
        mf = mins_j[keep] if use_clean else mins_j
        mean_j, mu_j, kpr_j, _, _ = bayes_projection(
            pf, H, k, la_j if has_last else None, lgp, k_new=k0, repl=M.repl,
            mins=mf if len(pf) >= 3 else None,
        )
        if ch != "points" and len(pf) >= 3:
            mp_j = minutes_projection(pf, mf, kpr_j if has_last else k, la_j if has_last else mu_j, ch[0])
            mean_j = ch[1] * mp_j + (1 - ch[1]) * mean_j
        hist.append(float(mean_j))
    return hist


def player_html(M, p, path):
    """Comprehensive player profile page: KPIs, stat splits (current + recent + last season + projected),
    projection breakdown, two trend charts, next 14 days schedule, teammate effects, and full game log."""
    import html
    import matplotlib
    matplotlib.use("Agg")
    _setup_fonts()
    import matplotlib.pyplot as plt
    prof = player_stats_summary(M, p)
    rep_lvl = M.repl
    psd_ = p.get("pred_sd", p["sd"])
    played = p["played"]
    last5_avg = float(np.mean([p["logs"][s_]["pts"] for s_ in played[-5:]])) if played else 0.0
    pr_ros = prof["ros_profile"]
    items = [
        ("Projection", f"{p['mean']:.1f} (±{p.get('mean_se', 0.0):.1f})"),
        ("ROS / Playoff proj", f"{pr_ros['proj_ros']:.1f} / {pr_ros['proj_playoff']:.1f}"),
        ("Floor / ceiling", f"{max(0, p['mean'] - 1.2816 * psd_):.0f} / {p['mean'] + 1.2816 * psd_:.0f}"),
        ("Season avg", f"{(p['season_avg'] or 0):.1f}"),
        ("Last 5 avg", f"{last5_avg:.1f}" if played else "—"),
        ("Proj min", f"{prof['proj_min']:.1f}"),
        ("Value / game", f"{pr_ros['ros_per_game']:+.2f}"),
        ("ROS / PO val", f"{prof['reg_excess']:.0f} / {prof['po_excess']:.0f}"),
        ("Playoff games", f"{prof['g_r1']} + {prof['g_r2']}"),
        ("Avail / Status", f"{prof['plays_pct'] * 100:.0f}% · {M.display_status(p)}"),
    ]
    owner = M.teams[p["owner"]]["name"] if p["owner"] else ("Waivers" if p["waivers"] else "Free agent")
    meta = [p["abbr"]]
    if p.get("slots"):
        meta.append(p["slots"])
    if p.get("age"):
        meta.append(f"age {p['age']}")
    meta += [owner, f"{p['n']} games", f"{p['avg_min']:.1f} min/g", f"{p['ppm']:.2f} pts/min"]
    my_name = M.teams[M.me]["name"] if M.me in M.teams else "Your team"
    grp_mine, grp_other, grp_fa = [], [], []
    for q in M.P.values():
        entry = {"name": q["name"], "label": f"{q['name']} ({q['abbr']} · {q['mean']:.1f})", "mean": round(q["mean"], 2)}
        if q.get("owner") == M.me:
            grp_mine.append(entry)
        elif q.get("owner"):
            entry["label"] = f"{q['name']} ({q['abbr']} · {M.teams[q['owner']]['name']} · {q['mean']:.1f})"
            grp_other.append(entry)
        else:
            grp_fa.append(entry)
    grp_mine.sort(key=lambda x: -x["mean"])
    grp_other.sort(key=lambda x: x["name"])
    grp_fa.sort(key=lambda x: -x["mean"])
    roster_json = json.dumps({
        "current": p["name"],
        "groups": [
            {"label": f"Your team ({my_name})", "items": [{"name": x["name"], "label": x["label"]} for x in grp_mine]},
            {"label": "Other rostered players", "items": [{"name": x["name"], "label": x["label"]} for x in grp_other]},
            {"label": "Free agents / Waivers", "items": [{"name": x["name"], "label": x["label"]} for x in grp_fa]},
        ],
    }, ensure_ascii=False).replace("</", "<\\/")
    out = [f"<script type='application/json' id='fm-player-roster'>{roster_json}</script>",
           f"<h1 data-player='{html.escape(p['name'], quote=True)}'>{html.escape(p['name'])}</h1><p>{' · '.join(meta)}</p>"]
    news_line = getattr(M, "news_info", {}).get(p["id"])
    ov = M.get_override(p["name"])
    if news_line or ov:
        note_bits = []
        if news_line:
            note_bits.append(f"<b>Latest news:</b> {news_line}")
        if ov:
            note_bits.append(f"<b>Active note:</b> {ov}")
        out.append("<div class='note'>" + " &nbsp;·&nbsp; ".join(note_bits) + "</div>")
    out.append(kpi_row(items))

    # Stat splits: Projected vs Recent vs Season vs Last Season
    out.append("<h2>Current, Recent & Projected Stats</h2>" + tbl(prof["splits"]))
    out.append("<h2>Projection Breakdown</h2>" + tbl(prof["breakdown"]))

    # Charts
    if played:
        pts = [p["logs"][s_]["pts"] for s_ in played]
        ladj = [p.get("adj_pts", {}).get(s_, p["logs"][s_]["pts"]) for s_ in played]
        mins = [p["logs"][s_]["min"] for s_ in played]
        proj_hist = player_proj_history(M, p)
        fig, ax = plt.subplots(figsize=(auto_width(len(pts)), 3.6))
        x = np.arange(len(pts))
        ax.bar(x, pts, color=["#5B8DEF" if v >= p["mean"] else "#B9C8EE" for v in pts], label="actual FPTS")
        ax.plot(x, ladj, color="#0F9D58", lw=1.3, marker="o", ms=3, alpha=0.8, label="luck-adj FPTS")
        ax.plot(x, proj_hist, color="#1d1d1f", lw=1.9, label=f"pre-game proj (now {p['mean']:.1f})")
        ax.axhspan(max(0, p["mean"] - p["sd"]), p["mean"] + p["sd"], color="#5B8DEF", alpha=0.07)
        ax.axhline(p["mean"], color="#1d1d1f", lw=0.9, ls=":", alpha=0.45)
        ax.axhline(rep_lvl, color="#F28B50", lw=1, ls="--", label=f"replacement {rep_lvl:.0f}")
        ax2 = ax.twinx()
        ax2.plot(x, mins, color="#888", lw=1, marker=".", ms=3)
        ax2.set_ylabel("minutes", color="#888")
        ax2.set_ylim(0, max(48, max(mins) + 2))
        spaced_ticks(ax, fig, x, [M.label(s_).split()[1] for s_ in played])
        ax.set_ylabel("fantasy points")
        ax.set_title("Every game this season (bars = actual, green = luck-adj, black = pre-game proj, grey = min)")
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.06, 1))
        for a in (ax, ax2):
            for sp_ in a.spines.values():
                sp_.set_visible(False)
        out.append(img_tag(fig_to_b64(fig), fig))
        plt.close(fig)

        # Chart 2: Rolling 5-game Minutes & Shot Volume (FGA + 0.44 * FTA)
        if len(played) >= 4:
            sh_vol = [p["logs"][s_]["sh"][1] + 0.44 * p["logs"][s_]["sh"][5] for s_ in played]
            w_roll = min(5, len(played))
            m_roll = [float(np.mean(mins[max(0, i - w_roll + 1):i + 1])) for i in range(len(mins))]
            v_roll = [float(np.mean(sh_vol[max(0, i - w_roll + 1):i + 1])) for i in range(len(sh_vol))]
            fig2, ax_m = plt.subplots(figsize=(auto_width(len(pts)), 2.8))
            ax_m.plot(x, m_roll, color="#5B8DEF", lw=2, label=f"{w_roll}-game avg minutes")
            ax_m.axhline(p["avg_min"], color="#5B8DEF", lw=0.9, ls=":", alpha=0.6)
            ax_m.set_ylabel("minutes", color="#5B8DEF")
            ax_m.set_ylim(max(0, min(m_roll) - 4), max(40, max(m_roll) + 3))
            ax_v = ax_m.twinx()
            ax_v.plot(x, v_roll, color="#E67C73", lw=2, label=f"{w_roll}-game shot vol (FGA+0.44·FTA)")
            ax_v.set_ylabel("shot volume", color="#E67C73")
            ax_v.set_ylim(0, max(10, max(v_roll) + 3))
            spaced_ticks(ax_m, fig2, x, [M.label(s_).split()[1] for s_ in played])
            ax_m.set_title("Role & Usage Trend (rolling 5-game minutes and shot volume)")
            h1, l1 = ax_m.get_legend_handles_labels()
            h2, l2 = ax_v.get_legend_handles_labels()
            ax_m.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.06, 1))
            for a in (ax_m, ax_v):
                for sp_ in a.spines.values():
                    sp_.set_visible(False)
            out.append(img_tag(fig_to_b64(fig2), fig2))
            plt.close(fig2)

    out.append("<h2>Upcoming Schedule (Next 14 Days)</h2>" + (tbl(prof["schedule"]) if len(prof["schedule"]) else "<p>No games in the next 14 days.</p>"))
    nxt_sp = next((s_ for s_ in range(M.cur_sp, M.cur_sp + 7) if s_ in M.games.get(p["team"], ())), M.cur_sp)
    vis_tm = [t for t in p["tm"] if t["n_without"] >= 3 or M.p_play(M.P[t["q"]], nxt_sp) <= TM_PRIOR_MIN_P]
    if vis_tm:
        tm = pd.DataFrame([{"when_this_teammate_sits": t["name"], "teammate_status": M.display_status(M.P[t["q"]]),
                            "pts_change": round(t["delta"], 1), "min_change": round(t["dmin"], 1),
                            "games_without": t["n_without"]} for t in vis_tm])
        out.append("<h2>Teammate Effects</h2>" + tbl(tm)
                   + "<p>Applied only on days the teammate is expected to miss (low-sample positional priors trigger only when confirmed OUT/IR).</p>")
    if len(prof["gamelog"]):
        out.append("<h2>Full Season Game Log (Most Recent First)</h2>" + tbl(prof["gamelog"]))
    html_report(out, path)


# ----------------------------------------------------------------------------- trade finder
TB_LABEL = {"ON_THE_BLOCK": "likely to trade", "UNTOUCHABLE": "not likely to trade"}


def trade_finder(M, give, playoff_weight=1.5, max_get=None, min_get=None, per_team=4, tol_pct=0.03,
                 star_pts=40.0, star_premium=0.20, likely_discount=0.05, unlikely_premium=0.25,
                 min_excess_ratio=None, excess_floor=30.0, opp_min_stream=None):
    """Fair offers from every other team for the players `give` (all from one team, M.me).

    Value of a player = his value above replacement per game times his remaining games, with playoff games
    counted `playoff_weight` times. For each team, every package of up to max(len(give) + 2, 4) of their
    players (by default one fewer to one more than you give) is scored for both sides, including the roster
    effect of uneven trades: the side that receives more players drops its least valuable ones (losing their
    value); the side that receives fewer gets open spots (the first worth about +1 point per game from
    streaming, each extra one half the one before). A side 'accepts' if its gain is at least
    -tol (a small loss is fine; nobody computes exactly), raised when it gives up a superstar (projection
    over star_pts) without getting one back, raised for players its owner marked not likely to trade and
    lowered for players marked likely to trade. Each team's offers are sorted by how much they help you
    among the ones both sides should accept; the closest misses are shown if none qualify."""
    from itertools import combinations
    T = M.me
    G = [M.find(x) for x in give]
    owners = {M.P[g]["owner"] for g in G}
    if owners != {T}:
        sys.exit("All the players you give must be on the same team (choose that team).")
    po = M.playoff_sps()
    cap_from = ((M.L.get("settings") or {}).get("rosterSettings") or {}).get("lineupSlotCounts") or {}
    cap = sum(int(v) for k, v in cap_from.items() if str(k) != "13") if cap_from else int(M.cfg.get("active_roster_size", 13))
    avg_games = np.mean([M.rem_games(i) for i in M.P if M.P[i]["owner"] in M.teams]) or 1.0

    prof = lambda i: M.player_ros_profile(i, playoff_weight=playoff_weight)
    val = lambda i: prof(i)["value"]
    sa_of = lambda i: (float(M.P[i]["season_avg"]) if (M.P[i].get("season_avg") is not None and M.P[i]["n"] > 0)
                       else prof(i)["proj_ros"])
    ex_sa = lambda ids: sum(max(0.0, sa_of(i) - excess_floor) for i in ids)
    ex_ros = lambda ids: sum(max(0.0, prof(i)["proj_ros"] - excess_floor) for i in ids)

    def tb(tid):
        return (M.L_teams.get(tid, {}).get("tradeBlock") or {}).get("players") or {}

    def roster(tid, ir=True):
        return [e["id"] for e in M.teams[tid]["roster"] if e["id"] in M.P and (ir or e["slot"] != 13)]

    def side(tid, out, inc):
        """Net value for team tid sending `out` and receiving `inc`, using the exact same weighted open-spot
        scaling and forced-drop rules as Model.trade()."""
        base_active = roster(tid, ir=False)
        active = [i for i in base_active if i not in out] + [i for i in inc if i not in base_active]
        cap_t = max(cap, len(base_active))
        excess = len(active) - cap_t
        avg_g = float(np.mean([prof(i)["wgames"] for i in list(out) + list(inc)])) if (out or inc) else avg_games
        drops, spot = [], 0.0
        if excess > 0:
            drops = sorted(active, key=val)[:excess]
        elif len(out) > len(inc):
            open_n = len(out) - len(inc) if excess == 0 else -excess
            spot = M.open_spot_value(active, open_n, avg_g)
        kept = [i for i in active if i not in drops]
        net = sum(val(i) for i in inc) - sum(val(i) for i in out) - sum(val(i) for i in drops) + spot
        return net, drops, spot, avg_g, kept

    star = lambda ids: [i for i in ids if prof(i)["proj_playoff"] > star_pts]
    out_val = sum(val(g) for g in G)
    ex_sa_g = ex_sa(G)
    ex_ros_g = ex_ros(G)
    t_status = tb(T)
    locked = {e["playerId"] for t in M.L_teams.values() for e in (t.get("roster") or {}).get("entries", [])
              if (e.get("playerPoolEntry") or {}).get("tradeLocked")}
    results = []
    for U in [t for t in M.teams if t != T]:
        status = tb(U)
        pool = [i for i in roster(U) if i not in locked]
        top = min(max_get or len(G) + 1, len(pool), 5)
        low = max(1, min_get or len(G) - 1)
        offers = []
        for k in range(low, top + 1):
            for P in combinations(pool, k):
                in_val = sum(val(i) for i in P)
                if in_val < 0.4 * out_val - 60 or in_val > 2.5 * out_val + 200:
                    continue  # nowhere near fair: skip early
                ex_sa_p, ex_ros_p = ex_sa(P), ex_ros(P)
                rat_sa = (ex_sa_g / ex_sa_p) if ex_sa_p > 0 else 99.0
                rat_ros = (ex_ros_g / ex_ros_p) if ex_ros_p > 0 else 99.0
                if min_excess_ratio is not None and rat_sa < min_excess_ratio:
                    continue
                nT, dT, sT, avg_g_t, _ = side(T, G, P)
                nU, dU, sU, _, keptU = side(U, P, G)
                keptU_sorted = sorted(keptU, key=lambda x: prof(x)["ros_per_game"])
                opp_stream_left = sum(1 for x in keptU_sorted if prof(x)["ros_per_game"] <= 0.5)
                opp_bot2 = ", ".join(f"{M.P[x]['name']} ({prof(x)['proj_ros']:.1f})" for x in keptU_sorted[:2])
                if opp_min_stream is not None and opp_stream_left < opp_min_stream:
                    continue
                tol = max(20.0, tol_pct * max(out_val, in_val))
                needU, needT, notes = -tol, -tol, []
                sU_ = star(P)
                if sU_ and not star(G):
                    needU += star_premium * sum(val(i) for i in sU_)
                    notes.append(f"{', '.join(M.P[i]['name'] for i in sU_)}: superstar, costs extra without one back")
                if star(G) and not sU_:
                    needT += star_premium * sum(val(i) for i in star(G))
                for i in P:
                    st = status.get(str(i)) or status.get(i)
                    if st == "UNTOUCHABLE":
                        needU += unlikely_premium * val(i)
                        notes.append(f"{M.P[i]['name']}: owner says not likely to trade")
                    elif st == "ON_THE_BLOCK":
                        needU -= likely_discount * val(i)
                        notes.append(f"{M.P[i]['name']}: owner says likely to trade")
                okU, okT = nU >= needU, nT >= needT
                # Perceived league fairness (matches Model.trade() veto_check using season-avg excess)
                perc_g = M.perceived_ros_excess(G)
                perc_p = M.perceived_ros_excess(P)
                perc_diff_pg = (perc_p - perc_g) / max(1.0, avg_games)
                if len(G) > len(P):
                    risk = 0 if perc_g >= perc_p else (1 if perc_p - perc_g <= 80 else 2)
                elif len(P) > len(G):
                    risk = 0 if perc_p >= perc_g else (1 if perc_g - perc_p <= 80 else 2)
                else:
                    risk = 0 if abs(perc_diff_pg) <= 2.5 else (1 if abs(perc_diff_pg) <= 5.5 else 2)
                if abs(len(P) - len(G)) >= 2:
                    risk += 1
                if (sU_ and not star(G)) or (star(G) and not sU_):
                    risk = max(risk, 1)
                pg = lambda ids: sum(sum(1 for x in M.games.get(M.P[i]["team"], ()) if x in po) for i in ids)
                offers.append({
                    "team": M.teams[U]["name"], "you_give": " + ".join(M.P[i]["name"] for i in G),
                    "you_get": " + ".join(f"{M.P[i]['name']} ({prof(i)['proj_ros']:.1f})" for i in P),
                    "your_gain": round(nT), "their_gain": round(nU), "balance": round(nT - nU),
                    "your_gain_per_game": round(nT / max(1.0, avg_g_t), 1),
                    "you_drop": ", ".join(M.P[i]["name"] for i in dT) or ("" if not sT else f"none ({len(G) - len(P)} open spot)"),
                    "they_drop": ", ".join(M.P[i]["name"] for i in dU) or ("" if not sU else f"none ({len(P) - len(G)} open spot)"),
                    "opp_stream_left": opp_stream_left,
                    "opp_bot2": opp_bot2,
                    "ex_ratio_sa": f"{rat_sa:.2f}x" if rat_sa < 99 else "n/a",
                    "ex_ratio_ros": f"{rat_ros:.2f}x" if rat_ros < 99 else "n/a",
                    "playoff_games_change": pg(P) - pg(G) if po else None,
                    "looks_fair_at_glance": f"give {perc_g:.0f} vs get {perc_p:.0f} ({perc_diff_pg:+.1f}/g)",
                    "veto_risk": ["low", "medium", "high"][min(2, risk)],
                    "notes": "; ".join(notes), "_ok": okU and okT, "_okU": okU, "_miss": max(0.0, needU - nU) + max(0.0, needT - nT),
                    "_ids": P})
        rank = {"low": 0, "medium": 1, "high": 2}
        ok = sorted([o for o in offers if o["_ok"]], key=lambda o: (rank[o["veto_risk"]], -o["your_gain"]))
        # vary the packages a little: don't show 4 offers built around the same player
        shown, used = [], {}
        for o in ok:
            key = max(o["_ids"], key=val)
            if used.get(key, 0) >= 2:
                continue
            used[key] = used.get(key, 0) + 1
            shown.append(o)
            if len(shown) >= per_team:
                break
        if not shown:
            near = sorted(offers, key=lambda o: o["_miss"])[:2]
            for o in near:
                o["notes"] = ("closest miss: " + ("they lose too much" if not o["_okU"] else "you lose too much")
                              + ("; " + o["notes"] if o["notes"] else ""))
            shown = near
        results.extend(shown)
    df = pd.DataFrame(results)
    if len(df):
        df = df.drop(columns=[c for c in df.columns if c.startswith("_")])
        if not po:
            df = df.drop(columns=["playoff_games_change"])
    gv = pd.DataFrame([{"player": M.P[g]["name"], "nba_team": M.P[g]["abbr"],
                        "projection": round(M.player_ros_profile(g, playoff_weight=playoff_weight)["proj_ros"], 1),
                        "plays_pct": round(100 * M.player_ros_profile(g, playoff_weight=playoff_weight)["plays_pct"]),
                        "games_left": M.rem_games(g),
                        "playoff_games": sum(1 for x in M.games.get(M.P[g]["team"], ()) if x in po),
                        "trade_value": round(val(g)),
                        "your_status": TB_LABEL.get((t_status.get(str(g)) or t_status.get(g)), "")} for g in G])
    return {"offers": df, "give": gv, "team": M.teams[T]["name"], "playoff_weight": playoff_weight,
            "cap": cap, "out_val": out_val, "excess_floor": excess_floor,
            "min_excess_ratio": min_excess_ratio, "opp_min_stream": opp_min_stream}


def trade_finder_html(M, r, path):
    filt_bits = []
    if r.get("min_excess_ratio") is not None:
        filt_bits.append(f"excess above {r.get('excess_floor', 30):g} FPPG ≥ {r['min_excess_ratio']:.2f}× (season avg)")
    if r.get("opp_min_stream") is not None:
        filt_bits.append(f"opponent keeps ≥ {r['opp_min_stream']} streaming spots")
    filt_note = (f"<p class='note'><b>Active filters:</b> {' · '.join(filt_bits)}.</p>" if filt_bits else "")
    css_note = (f"<p class='note'>Trade value uses day-by-day teammate-adjusted ROS value (stripping injury exits &amp; "
                f"1st-game-back rust and unwinding short-term teammate-injury boosts when injured teammates return), "
                f"with playoff games counted {r['playoff_weight']:g}×. Uneven trades include forced drops or "
                f"diminishing-returns open-spot streaming value scaled by playoff-weighted games (identical to Trade Check). "
                f"Superstars (playoff projection over 40) cost about 20% extra unless one comes back. Owners' trade-block marks "
                f"count: not likely costs 25% extra, likely is 5% cheaper. 'ex_ratio_sa/ros' compares combined excess above "
                f"{r.get('excess_floor', 30):g} FPPG (give ÷ get); 'opp_stream_left' counts opponent active players at or "
                f"below replacement (VOR/g ≤ 0.5) remaining after their forced drop.</p>")
    offers = r["offers"]
    body = [f"<h1>Trade finder: {r['team']}</h1>", "<h3>You give</h3>", tbl(r["give"]), filt_note, css_note]
    if len(offers):
        rk = offers["veto_risk"].map({"low": 0, "medium": 1, "high": 2})
        best = offers.assign(_r=rk).sort_values(["_r", "your_gain"], ascending=[True, False]).drop(columns=["_r"])
        best = best[~best["notes"].str.startswith("closest miss")]
        if len(best):
            body.append("<h2>Best fair offers across the league</h2>" + tbl(best.head(10)))
        for team, g in offers.groupby("team", sort=False):
            body.append(f"<h2>{team}</h2>" + tbl(g.drop(columns=["team"])))
        body.append("<p>" + csv_link(offers, "trade_offers.csv", "Download all offers (CSV)") + "</p>")
    else:
        body.append("<p>No offers found.</p>")
    html_report(body, path)


# ----------------------------------------------------------------------------- season & playoff outlook
def season_outlook(M, n=3000, seed=42):
    """Full rest-of-season + playoff bracket outlook:
    - Standings, All-Play record, and schedule luck across completed weeks
    - Remaining regular-season matchup win% for M.me (equal streaming vs historical streaming habits)
    - Playoff round scoring projections, head-to-head win% matrix, and top-10 schedule game counts
    - Full-season + bracket championship odds (both equal streaming and historical streaming habits)."""
    tids = sorted(M.teams.keys())
    L = M.L
    ss = (L.get("settings") or {}).get("scheduleSettings") or {}
    reg_end = int(ss.get("matchupPeriodCount") or 19)
    po_teams = int(ss.get("playoffTeamCount") or 4)
    rounds = M.playoff_rounds()

    # 1) Historical weekly scores & All-Play record (completed weeks 2..cur_week-1)
    by_w = {}
    for m in L.get("schedule") or []:
        w = int(m.get("matchupPeriodId") or 0)
        if not (2 <= w < M.cur_week):
            continue
        for side in ("home", "away"):
            s = m.get(side) or {}
            tid = s.get("teamId")
            if tid in M.teams:
                by_w.setdefault(w, {})[tid] = float(s.get("totalPoints") or 0.0)
    done_wks = sorted(by_w.keys())
    rec_map = {}
    for t in L.get("teams") or []:
        ov = ((t.get("record") or {}).get("overall")) or {}
        rec_map[t["id"]] = (int(ov.get("wins") or 0), int(ov.get("losses") or 0),
                            int(ov.get("ties") or 0), float(ov.get("pointsFor") or 0.0),
                            float(ov.get("pointsAgainst") or 0.0))
    st_rows = []
    for tid in tids:
        wins, losses, ties, pf_all, pa_all = rec_map.get(tid, (0, 0, 0, 0.0, 0.0))
        ap_w = sum(sum(1 for o, p in by_w[w].items() if o != tid and by_w[w].get(tid, 0.0) > p) for w in done_wks)
        ap_l = sum(sum(1 for o, p in by_w[w].items() if o != tid and by_w[w].get(tid, 0.0) < p) for w in done_wks)
        ap_pct = (100.0 * ap_w / max(1, ap_w + ap_l))
        wk_pts = [by_w[w].get(tid, 0.0) for w in done_wks]
        avg_wk = float(np.mean(wk_pts)) if wk_pts else 0.0
        exp_w = (ap_w / max(1, ap_w + ap_l)) * (wins + losses + ties)
        tot_moves = sum(int(v) for k, v in (M.teams[tid].get("acq") or {}).items()
                        if str(k).isdigit() and 2 <= int(k) < M.cur_week)
        st_rows.append({
            "team": M.teams[tid]["name"],
            "record": f"{wins}-{losses}" + (f"-{ties}" if ties else ""),
            "PF": round(pf_all),
            "PA": round(pa_all),
            "avg_wk": round(avg_wk, 1),
            "all_play": f"{ap_w}-{ap_l}",
            "all_play_pct": round(ap_pct, 1),
            "luck_wins": round(wins - exp_w, 1),
            "moves_used": tot_moves,
            "stream_pts_wk": round(M.stream_estimate(tid), 1),
        })
    standings = pd.DataFrame(st_rows).sort_values(["all_play_pct", "PF"], ascending=False)

    # Helper to simulate a list of scoring periods `sps` for all teams using future_ir_plan
    def sim_span(sps, week_for_ir, seed_, cur_scores_week=None, stream_wks=0.0):
        rng_ = np.random.default_rng(seed_)
        plans = {tid: M.future_ir_plan(week_for_ir, tid)[0] for tid in tids}
        totals = {tid: np.zeros(n) for tid in tids}
        if cur_scores_week is not None:
            for m in L.get("schedule") or []:
                if int(m.get("matchupPeriodId") or 0) == cur_scores_week:
                    for side in ("home", "away"):
                        s = m.get(side) or {}
                        if s.get("teamId") in totals:
                            totals[s["teamId"]][:] = float(s.get("totalPoints") or 0.0)
        week_offsets, h_state = {}, {}
        for sp in sps:
            dls = {tid: M.day_list(tid, sp, plans[tid]) for tid in tids}
            day_ctx = {"sp": sp, "av": {}, "game_shocks": {}, "team_shocks": {}, "h_state": h_state}
            for dl in dls.values():
                for x in dl[0]:
                    if x["id"] not in day_ctx["av"]:
                        day_ctx["av"][x["id"]] = (x["p"], M._sample_av(x["id"], x["p"], n, rng_, h_state))
            for tid in tids:
                a, _ = M._sim_day(dls[tid], n, rng_, week_offsets, day_ctx)
                totals[tid] += a
        if stream_wks > 0:
            for tid in tids:
                g = M.stream_estimate(tid) * stream_wks
                if g > 0:
                    totals[tid] += rng_.normal(g, 0.7 * g, n)
        return totals

    # 2) Remaining regular-season schedule & per-week simulation
    reg_sched = {}
    for m in L.get("schedule") or []:
        w = int(m.get("matchupPeriodId") or 0)
        if M.cur_week <= w <= reg_end:
            h = (m.get("home") or {}).get("teamId")
            a = (m.get("away") or {}).get("teamId")
            if h in M.teams and a in M.teams:
                reg_sched.setdefault(w, []).append((h, a))

    wk_eq, wk_st = {}, {}
    rem_rows = []
    for w in sorted(reg_sched):
        sps_full = M.week_sps(w)
        sps = M.rem_sps(w)
        frac = len(sps) / max(1, len(sps_full))
        wk_eq[w] = sim_span(sps, w, seed + 100 + w, cur_scores_week=(w if w == M.cur_week else None), stream_wks=0.0)
        # Add historical streaming separately on top of identical base draws for apples-to-apples comparison
        rng_s = np.random.default_rng(seed + 500 + w)
        wk_st[w] = {}
        for tid in tids:
            g = M.stream_estimate(tid) * (len(sps) / 7.0)
            wk_st[w][tid] = wk_eq[w][tid] + (rng_s.normal(g, 0.7 * g, n) if g > 0 else 0.0)
        pair = next((p for p in reg_sched[w] if M.me in p), None)
        if pair:
            oid = pair[1] if pair[0] == M.me else pair[0]
            me_eq, op_eq = wk_eq[w][M.me], wk_eq[w][oid]
            me_st, op_st = wk_st[w][M.me], wk_st[w][oid]
            pl_me, _ = M.future_ir_plan(w, M.me)
            pl_op, _ = M.future_ir_plan(w, oid)
            sg_me = sum(sum(sorted((x["p"] for x in M.day_list(M.me, s, pl_me)[0]), reverse=True)[:M.slots]) for s in sps)
            sg_op = sum(sum(sorted((x["p"] for x in M.day_list(oid, s, pl_op)[0]), reverse=True)[:M.slots]) for s in sps)
            rem_rows.append({
                "week": w,
                "dates": f"{M.label(sps_full[0])} - {M.label(sps_full[-1])}",
                "opponent": M.teams[oid]["name"],
                "win_pct_equal": round(100.0 * float((me_eq > op_eq).mean()), 1),
                "proj_equal": f"{me_eq.mean():.0f} - {op_eq.mean():.0f}",
                "margin_equal": round(float((me_eq - op_eq).mean())),
                "win_pct_hist_stream": round(100.0 * float((me_st > op_st).mean()), 1),
                "starter_games": f"{sg_me:.1f} vs {sg_op:.1f}",
            })
    remaining = pd.DataFrame(rem_rows)

    # 3) Playoff round simulations & schedule game counts
    r_eq, r_st = [], []
    po_sched_rows = []
    for rnum, rsps in rounds:
        s_sorted = sorted(rsps)
        w_start = next((w_ for w_ in range(reg_end + 1, reg_end + 10) if s_sorted[0] in M.week_sps(w_)), reg_end + 1)
        tot_eq = sim_span(s_sorted, w_start, seed + 900 + rnum, stream_wks=0.0)
        rng_s = np.random.default_rng(seed + 1100 + rnum)
        n_wks = len(s_sorted) / 7.0
        tot_st = {tid: tot_eq[tid] + (rng_s.normal(M.stream_estimate(tid) * n_wks,
                                                   0.7 * M.stream_estimate(tid) * n_wks, n)
                                      if M.stream_estimate(tid) > 0 else 0.0) for tid in tids}
        r_eq.append(tot_eq)
        r_st.append(tot_st)

    for tid in tids:
        top10 = sorted([e["id"] for e in M.teams[tid]["roster"] if e["id"] in M.P],
                       key=lambda i: -M.player_ros_profile(i)["proj_playoff"])[:10]
        rec_ = {"team": M.teams[tid]["name"]}
        for idx_, (rnum, rsps) in enumerate(rounds):
            g_tot = sum(sum(1 for s in rsps if s in M.games.get(M.P[i]["team"], ())) for i in top10)
            rec_[f"R{rnum}_proj"] = f"{r_eq[idx_][tid].mean():.0f} ± {r_eq[idx_][tid].std():.0f}"
            rec_[f"R{rnum}_top10_g"] = g_tot
        if len(rounds) >= 2:
            rec_["R2_minus_R1_g"] = rec_["R2_top10_g"] - rec_["R1_top10_g"]
        po_sched_rows.append(rec_)
    po_schedule = pd.DataFrame(po_sched_rows)

    # Head-to-head playoff matrix for M.me
    h2h_rows = []
    if rounds:
        for oid in tids:
            if oid == M.me:
                continue
            row = {"opponent": M.teams[oid]["name"]}
            for idx_, (rnum, _) in enumerate(rounds):
                row[f"R{rnum}_win_equal"] = f"{100 * float((r_eq[idx_][M.me] > r_eq[idx_][oid]).mean()):.1f}%"
                row[f"R{rnum}_margin"] = round(float((r_eq[idx_][M.me] - r_eq[idx_][oid]).mean()))
                row[f"R{rnum}_win_hist"] = f"{100 * float((r_st[idx_][M.me] > r_st[idx_][oid]).mean()):.1f}%"
            h2h_rows.append(row)
    po_h2h = pd.DataFrame(h2h_rows)

    # 4) Bracket odds (supports 4-team 2-round playoffs cleanly)
    def bracket_odds(wk_scores, rd_scores):
        base_w = {t: rec_map.get(t, (0, 0, 0, 0, 0))[0] for t in tids}
        base_pf = {t: rec_map.get(t, (0, 0, 0, 0, 0))[3] for t in tids}
        made_po = {t: 0 for t in tids}
        seeds = {t: [0] * len(tids) for t in tids}
        made_f = {t: 0 for t in tids}
        won = {t: 0 for t in tids}
        r1_opps = {t: 0 for t in tids}
        for i in range(n):
            wins = dict(base_w)
            pf = dict(base_pf)
            for w, pairs in reg_sched.items():
                for h, a in pairs:
                    sh, sa = wk_scores[w][h][i], wk_scores[w][a][i]
                    pf[h] += sh
                    pf[a] += sa
                    if sh > sa:
                        wins[h] += 1
                    elif sa > sh:
                        wins[a] += 1
                    else:
                        wins[h] += 0.5
                        wins[a] += 0.5
            order = sorted(tids, key=lambda t: (wins[t], pf[t]), reverse=True)
            for idx_, t in enumerate(order):
                seeds[t][idx_] += 1
            top = order[:min(po_teams, len(order))]
            for t in top:
                made_po[t] += 1
            if len(rd_scores) >= 2 and len(top) >= 4:
                s1, s2, s3, s4 = top[:4]
                if M.me in (s1, s4):
                    r1_opps[s4 if s1 == M.me else s1] += 1
                elif M.me in (s2, s3):
                    r1_opps[s3 if s2 == M.me else s2] += 1
                w1 = s1 if rd_scores[0][s1][i] >= rd_scores[0][s4][i] else s4
                w2 = s2 if rd_scores[0][s2][i] >= rd_scores[0][s3][i] else s3
                made_f[w1] += 1
                made_f[w2] += 1
                champ = w1 if rd_scores[1][w1][i] >= rd_scores[1][w2][i] else w2
                won[champ] += 1
            elif len(rd_scores) >= 1 and len(top) >= 2:
                s1, s2 = top[:2]
                made_f[s1] += 1
                made_f[s2] += 1
                champ = s1 if rd_scores[0][s1][i] >= rd_scores[0][s2][i] else s2
                won[champ] += 1
        rows_ = []
        for t in sorted(tids, key=lambda x: (-won[x], -made_f[x], -made_po[x])):
            rows_.append({
                "team": M.teams[t]["name"],
                "make_po_pct": round(100.0 * made_po[t] / n, 1),
                "seed_1_pct": round(100.0 * seeds[t][0] / n, 1),
                "seed_2_pct": round(100.0 * seeds[t][1] / n, 1),
                "seed_3_pct": round(100.0 * seeds[t][2] / n, 1) if len(tids) > 2 else 0.0,
                "seed_4_pct": round(100.0 * seeds[t][3] / n, 1) if len(tids) > 3 else 0.0,
                "finals_pct": round(100.0 * made_f[t] / n, 1),
                "champ_pct": round(100.0 * won[t] / n, 1),
            })
        opps_txt = ", ".join(f"{M.teams[t]['name']} {100 * c / max(1, made_po[M.me]):.0f}%"
                             for t, c in sorted(r1_opps.items(), key=lambda x: -x[1]) if c > 0)
        return pd.DataFrame(rows_), opps_txt

    ch_eq, opps_eq = bracket_odds(wk_eq, r_eq)
    ch_st, opps_st = bracket_odds(wk_st, r_st)
    return {
        "n": n, "standings": standings, "remaining": remaining,
        "po_schedule": po_schedule, "po_h2h": po_h2h,
        "championship_equal": ch_eq, "championship_hist": ch_st,
        "r1_opps_equal": opps_eq, "r1_opps_hist": opps_st,
        "rounds": [(rnum, f"{M.label(min(s))} - {M.label(max(s))}") for rnum, s in rounds],
    }


def outlook_html(M, out, path):
    import matplotlib
    matplotlib.use("Agg")
    _setup_fonts()
    import matplotlib.pyplot as plt
    me_nm = M.teams[M.me]["name"]
    eq_df, st_df = out["championship_equal"], out["championship_hist"]
    me_eq = eq_df[eq_df["team"] == me_nm].iloc[0] if len(eq_df) else None
    me_st = st_df[st_df["team"] == me_nm].iloc[0] if len(st_df) else None
    kitems = []
    if me_eq is not None:
        kitems += [
            ("Playoff odds (equal)", f"{me_eq['make_po_pct']:.1f}%"),
            ("Finals odds (equal)", f"{me_eq['finals_pct']:.1f}%"),
            ("Title odds (equal)", f"{me_eq['champ_pct']:.1f}%"),
            ("Title odds (hist. stream)", f"{me_st['champ_pct']:.1f}%"),
            ("Simulations", f"{out['n']:,}"),
        ]
    # Championship odds grouped bar chart
    chart = ""
    if len(eq_df) and len(st_df):
        teams_ord = list(eq_df["team"])
        eq_map = dict(zip(eq_df["team"], eq_df["champ_pct"]))
        st_map = dict(zip(st_df["team"], st_df["champ_pct"]))
        x = np.arange(len(teams_ord))
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        ax.bar(x - 0.18, [eq_map[t] for t in teams_ord], width=0.36, label="Equal streaming", color="#2f6fe4")
        ax.bar(x + 0.18, [st_map[t] for t in teams_ord], width=0.36, label="Historical streaming", color="#8ab4f8")
        ax.set_xticks(x)
        ax.set_xticklabels([t[:16] for t in teams_ord], rotation=12, ha="right")
        ax.set_ylabel("Championship probability (%)")
        ax.set_title("Championship odds: pure roster strength vs. streaming habits")
        ax.legend()
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        chart = f"<p><img src='data:image/png;base64,{fig_to_b64(fig)}' style='max-width:100%'></p>"
        plt.close(fig)
    rd_lbl = " · ".join(f"R{r}: {d}" for r, d in out["rounds"])
    parts = [
        f"<h1>Season &amp; playoff outlook: {me_nm}</h1>",
        f"<p class='note'>As of {M.label(M.cur_sp)} (week {M.cur_week}) · {out['n']:,} simulations · "
        f"non-season-ending IR stars auto-activate once playable (≥40% chance). {rd_lbl}</p>",
        kpi_row(kitems) if kitems else "",
        chart,
        "<h2>Championship odds — equal streaming (pure roster + IR returns)</h2>",
        (f"<p class='note'>Likely R1 opponent for {me_nm}: {out['r1_opps_equal']}</p>" if out["r1_opps_equal"] else ""),
        tbl(eq_df),
        "<h2>Championship odds — historical streaming habits</h2>",
        (f"<p class='note'>Uses each team's saved weekly streaming estimate. Likely R1 opponent for {me_nm}: {out['r1_opps_hist']}</p>" if out["r1_opps_hist"] else ""),
        tbl(st_df),
        f"<h2>Remaining regular-season matchups: {me_nm}</h2>",
        tbl(out["remaining"]) if len(out["remaining"]) else "<p>Regular season complete.</p>",
        f"<h2>Playoff head-to-head matrix: {me_nm}</h2>",
        tbl(out["po_h2h"]) if len(out["po_h2h"]) else "<p>No playoff rounds found.</p>",
        "<h2>Playoff scoring &amp; top-10 schedule volume</h2>",
        tbl(out["po_schedule"]),
        "<h2>Standings, All-Play record &amp; schedule luck</h2>",
        "<p class='note'>All-Play counts how many other teams you would have beaten each week. Positive luck_wins = more wins than expected from your weekly scores.</p>",
        tbl(out["standings"]),
    ]
    html_report(parts, path)


def trade_html(M, t, path):
    import html
    import matplotlib
    matplotlib.use("Agg")
    _setup_fonts()
    import matplotlib.pyplot as plt
    df = pd.DataFrame(t["rows"])
    verdict = "Accept" if t["net"] > 20 else ("Decline" if t["net"] < -20 else "Close to even")
    kitems = [("Net", f"{t['net']:+.0f} season pts"), ("Per game", f"{t['per_game']:+.1f}"),
              ("Roster spot", f"{t['spot_value']:+.0f}"), ("Verdict", verdict)]
    if t.get("p25") is not None and t.get("p75") is not None:
        kitems.insert(1, ("Range (25–75%)", f"{t['p25']:+.0f} to {t['p75']:+.0f}"))
    if t.get("playoff_fit_delta") is not None:
        kitems.insert(3, ("Playoff lineup fit", f"{t['playoff_fit_delta']:+.0f} pts"))
    if t.get("drops"):
        kitems.insert(-1, ("Forced drop", ", ".join(t["drops"]) + f" (−{t.get('drop_value', 0):.0f})"))
    if t.get("playoff_games_change") is not None:
        kitems.insert(-1, ("Playoff games", f"{t['playoff_games_change']:+d}"))
    out = ["<h1>Trade check</h1>", kpi_row(kitems)]
    if t.get("warnings"):
        wlist = "".join(f"<li>{html.escape(w_)}</li>" for w_ in t["warnings"])
        out.append(f"<div style='background:#fff4e5;border-left:4px solid #e67e22;padding:10px 14px;margin:12px 0;border-radius:4px'>"
                   f"<b>Trade alerts</b><ul style='margin:6px 0 0 18px'>{wlist}</ul></div>")
    if t.get("veto_check"):
        bg = "#eef7ee" if t.get("veto_ok", True) else "#fdecea"
        bc = "#2e7d32" if t.get("veto_ok", True) else "#c62828"
        out.append(f"<p style='background:{bg};border-left:4px solid {bc};padding:8px 12px;border-radius:4px'>"
                   f"<b>League fairness:</b> {html.escape(t['veto_check'])}</p>")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(df) + 1.2))
    y = np.arange(len(df))
    ax.barh(y, [v if sd == "get" else -v for v, sd in zip(df["value"], df["side"])],
            color=["#5B8DEF" if sd == "get" else ("#9AA3AF" if sd == "forced_drop" else "#F28B50") for sd in df["side"]])
    ax.set_yticks(y, [f"{'+' if sd == 'get' else ('drop ' if sd == 'forced_drop' else '−')} {n}"
                      for n, sd in zip(df["player"], df["side"])])
    ax.axvline(0, color="#222", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Rest-of-season points above replacement (get = +, give/drop = −)")
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    out.append(img_tag(fig_to_b64(fig), fig))
    plt.close(fig)
    pw = t.get("playoff_weight", 1.5)
    out.append(tbl(df) + f"<p>Value sums day-by-day teammate-adjusted (day_mean − replacement {M.repl:.1f}) × "
               f"chance he plays across remaining games (playoff games count {pw:g}×). "
               f"<b>ros_proj</b> strips injury exits &amp; 1st-game-back rust; <b>near_3w</b> vs <b>playoff_proj</b> "
               f"shows short-term teammate-injury boosts unwinding when teammates return. "
               f"<b>Playoff lineup fit</b> measures actual 10-starter playoff points gained/lost on your roster.</p>")
    html_report(out, path)


REPORT_CSS = ("body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1280px;margin:24px auto;padding:0 16px;color:#1d1d1f}"
           "h1{font-size:24px}h2{font-size:19px;margin-top:34px;border-bottom:1px solid #ddd;padding-bottom:4px}"
           "table{border-collapse:collapse;font-size:12.5px;margin:8px 0 16px}td,th{border:1px solid #e3e3e3;padding:4px 7px;text-align:left}"
           "th{background:#f5f6f8;position:sticky;top:0}.kpi{display:flex;gap:14px;flex-wrap:wrap}.kpi div{background:#f5f6f8;border-radius:8px;padding:10px 14px}"
           ".kpi b{display:block;font-size:20px}.scroll{max-height:520px;overflow:auto}pre{background:#f5f6f8;padding:10px;border-radius:6px}"
           "thead{position:sticky;top:0;z-index:1}th{position:static}th.sortable{cursor:pointer;user-select:none;white-space:nowrap}"
           "th.sortable:hover{background:#e8ebf0}th[data-dir=asc]::after{content:' \\25B2';font-size:9px}th[data-dir=desc]::after{content:' \\25BC';font-size:9px}"
           "tr.filters th{background:#fff;padding:2px}tr.filters input{width:100%;min-width:48px;box-sizing:border-box;font-size:11px;padding:2px 4px;border:1px solid #d6d6d6;border-radius:4px}"
           ".count{font-size:11.5px;color:#666;margin-top:10px}tbody tr:hover{background:#fafbfd}"
           "table.dt td{white-space:nowrap}table.dt td.long{white-space:normal;min-width:280px}")


def html_report(sections, path):
    css = REPORT_CSS
    with open(path, "w") as f:
        f.write(f"<html><head><meta charset='utf-8'><title>Fantasy model report</title><style>{css}</style></head><body>")
        f.write("".join(sections))
        f.write(TABLE_JS + "</body></html>")


def kpis(summary):
    items = [("Win chance", f"{summary['win_pct']}%"), ("Projected", f"{summary['proj_you']} - {summary['proj_opp']}"),
             ("Margin", f"{summary['margin_mean']:+} ± {summary['margin_sd']}"),
             ("80% range", f"{summary['margin_p10']:+} to {summary['margin_p90']:+}"),
             ("Current score", summary["current"]), ("Moves used", f"{summary['moves_used']}" + (f" of {summary['move_limit']}" if summary['move_limit'] else " (no limit)")),
             ("Opponent's future pickups", f"+{summary.get('opp_stream', 0)} expected")]
    if summary.get("live_left"):
        items[4] = ("Live score", summary["current"])
        items.append(("Still to come in games in progress", summary["live_left"]))
    html = kpi_row(items)
    lt = summary.get("live_table")
    if lt is not None and len(lt):
        html += ("<h3>Games in progress (starters only)</h3>"
                 "<p class='note'>Points so far are already in the live score. "
                 "The rest is his usual game times the share of the game left.</p>" + tbl(lt))
    return html


def tbl(df, scroll=False):
    h = df.to_html(index=False, border=0, na_rep="", classes="dt")
    return f"<div class='scroll'>{h}</div>" if scroll else h


def plan_ahead(M, w, win_now, keep=(), log=print, milp_time_limit=20):
    """When this week is decided (win chance at or above decided_high, or at or below decided_low), plan next
    week now: moves that would start before next week's first game are made right away instead, so you get
    next week's best pickups before anyone else. A drop is moved up only if this week's win chance stays on
    the same side of the line; otherwise it waits until after this week's last game. Returns None if the week
    isn't decided or there's no next matchup."""
    hi, lo = float(M.cfg.get("decided_high", 0.95)), float(M.cfg.get("decided_low", 0.05))
    if w != M.cur_week or lo < win_now < hi:
        return None
    nw = w + 1
    if M.opp_of(nw) is None:
        return None
    log(f"Week {w} is decided ({win_now:.0%}); planning week {nw} now...")
    # Moves made now count toward THIS week's limit, so next week can use its own limit plus this week's
    # spare moves (spent before next week starts).
    spare = M.moves_left(w) if M.move_limit(w) is not None else int(M.cfg.get("max_planned_moves", 10))
    acq = M.teams[M.me]["acq"]
    saved = (acq.get(str(nw)), M.cfg.get("max_planned_moves", 10))
    acq[str(nw)] = int(acq.get(str(nw), 0)) - spare
    M.cfg["max_planned_moves"] = int(saved[1]) + spare
    try:
        bpn, ir_n = M.ir_returns(nw, None, keep=keep)
        bpn = bpn if (bpn["adds"] or bpn["drops"]) else None
        pr = M.plan(nw, None, bpn, keep=keep)
        pq = M.plan_milp(nw, None, bpn, keep=keep, time_limit=milp_time_limit) if ensure_solver() else None
    finally:
        if saved[0] is None:
            acq.pop(str(nw), None)
        else:
            acq[str(nw)] = saved[0]
        M.cfg["max_planned_moves"] = saved[1]
    best = pq or pr
    first_next = M.week_sps(nw)[0]
    started = any(v.get("state") in ("in", "post") for v in (getattr(M, "live", None) or {}).values())
    now_sp = M.cur_sp + 1 if started else M.cur_sp  # adds after today's first game start tomorrow
    early_all = [s_ for s_ in best["steps"] if s_["from"] == first_next]
    early = early_all[:spare]                       # this week's spare moves: make them now
    monday = early_all[spare:]                      # the rest count toward next week: make them before its first game
    later = [s_ for s_ in best["steps"] if s_["from"] != first_next]
    # does making them now hurt this week?
    cur_bp, _ = M.ir_returns(w, None, keep=keep)
    adds = list(cur_bp["adds"]) + [{"id": s_["add"], "from": now_sp} for s_ in early]
    drops = list(cur_bp["drops"]) + [{"id": s_["drop"], "from": now_sp} for s_ in early if s_.get("drop")]
    after = M.simulate(w, {"adds": adds, "drops": drops}, seed=99)["win"]
    same_side = (after >= hi - 0.01) if win_now >= hi else True
    now_txt, wait_txt = [], []
    for s_ in early:
        c = M.P[s_["add"]]
        d = f", drop {M.P[s_['drop']]['name']}" if s_.get("drop") else ""
        txt = f"Add {c['name']} ({c['abbr']}, {c['mean']:.1f} ±{c['sd']:.1f}){d}"
        (now_txt if same_side else wait_txt).append(txt)
    mon_txt = [f"Add {M.P[s_['add']]['name']} ({M.P[s_['add']]['abbr']}, {M.P[s_['add']]['mean']:.1f} "
               f"±{M.P[s_['add']]['sd']:.1f})" + (f", drop {M.P[s_['drop']]['name']}" if s_.get("drop") else "")
               for s_ in monday]
    return {"week": nw, "opponent": M.teams[M.opp_of(nw)]["name"], "win_now": win_now, "pr": pr, "pq": pq,
            "spare": spare, "monday": mon_txt, "first_next": M.label(first_next),
            "now": now_txt, "wait": wait_txt, "later": [M.move_text(s_) for s_ in later],
            "this_week_after": after, "start": best["start"]["win"], "end": best["end"]["win"],
            "margin": float(best["end"]["margin"].mean()), "ir": [n_["text"] for n_ in ir_n]}


def plan_ahead_html(M, w, pa):
    if not pa:
        return ""
    side = "won" if pa["win_now"] >= 0.5 else "lost"
    li = lambda xs: "".join(f"<li>{x}</li>" for x in xs)
    body = (f"<div class='box' style='background:#eef3fd;border:1px solid #9db8ef;border-radius:8px;padding:10px 14px;margin:12px 0'>"
            f"<b>Week {w} is all but {side}</b> ({pa['win_now'] * 100:.0f}% win chance), so extra moves barely matter now. "
            f"<b>Set up week {pa['week']} vs {pa['opponent']} instead</b> "
            f"(win {pa['start'] * 100:.0f}% → {pa['end'] * 100:.0f}% with these moves, margin {pa['margin']:+.0f}):")
    if pa["now"]:
        body += (f"<ul style='margin:6px 0'><b>Now</b>, with this week's spare moves ({len(pa['now'])} of "
                 f"{pa['spare']} left), to get them before anyone else{li(pa['now'])}</ul>")
        if pa["win_now"] >= 0.5:
            body += f"<p style='margin:2px 0'>This week stays at {pa['this_week_after'] * 100:.0f}% after these moves.</p>"
    if pa["wait"]:
        body += (f"<ul style='margin:6px 0'><b>After this week's last game</b> (making them now would drop this week "
                 f"to {pa['this_week_after'] * 100:.0f}%){li(pa['wait'])}</ul>")
    if pa.get("monday"):
        body += (f"<ul style='margin:6px 0'><b>Before {pa['first_next']} games</b> (these count toward next week's "
                 f"limit){li(pa['monday'])}</ul>")
    if pa["later"]:
        body += f"<ul style='margin:6px 0'><b>Later next week</b>{li(pa['later'])}</ul>"
    if pa["ir"]:
        body += "<p style='margin:2px 0'>" + " ".join(pa["ir"]) + "</p>"
    if not (pa["now"] or pa["wait"] or pa["later"] or pa.get("monday")):
        body += " no moves clear the bar yet."
    return body + (f"<p style='margin:2px 0;font-size:12.5px'>Switches back to this week if the win chance moves back between "
                   f"{M.cfg.get('decided_low', 0.05) * 100:.0f}% and {M.cfg.get('decided_high', 0.95) * 100:.0f}%.</p></div>")


def today_moves(M, w, steps, first):
    """Plan steps that happen today ('now') or tonight (after today's games), as text."""
    out = []
    for s_ in steps or []:
        if s_["from"] == first:
            txt = M.move_text(s_)
            if w != M.cur_week:
                txt = txt.replace(f"after {M.label(first - 1)} games", f"before {M.label(first)} games")
            out.append(txt)
        elif s_["from"] == first + 1 and w == M.cur_week:
            out.append(M.move_text(s_).replace(f"after {M.label(first)} games", "tonight, after today's games"))
    return out


# ----------------------------------------------------------------------------- live page
LIVE_DIR = os.path.join(HERE, ".live")


def _write_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, default=str)
    os.replace(tmp, path)


def run_live(cfg, args):
    """Keeps the league in memory and rewrites a state file the app's Live page shows:
    every couple of minutes during games (live score, games in progress, win chance), every 10 minutes
    otherwise, and a full re-plan (fresh data, injury news, integer program, greedy plan) every 30 minutes
    or as soon as something changes: a new day, a roster move, an injury status, or your Settings."""
    os.makedirs(LIVE_DIR, exist_ok=True)
    path = os.path.join(LIVE_DIR, f"state_{cfg['team_id']}.json")
    full_every = 60 * float(cfg.get("live_full_minutes", 30))
    quick_game, quick_idle = 60 * float(cfg.get("live_game_minutes", 2)), 60 * float(cfg.get("live_idle_minutes", 10))
    live_sims = int(cfg.get("live_simulations", 4000))
    cfg_mtime = lambda: os.path.getmtime(args.config) if os.path.exists(args.config) else 0
    parent = getattr(args, "parent", None)
    M, full, why, last_full, seen_cfg = None, {}, ["starting up"], 0.0, cfg_mtime()
    decided_now, hi_, lo_ = False, 0.95, 0.05
    state = {"status": "starting", "message": "Loading your league...", "version": 0}
    try:
        if os.path.isfile(path) and time.time() - os.path.getmtime(path) < 1200:
            with open(path) as fh:
                prev = json.load(fh)
            if isinstance(prev, dict) and prev.get("top_html"):
                state = prev
                state.update({"status": "updating", "message": "Refreshing league...",
                              "version": int(prev.get("version", 0)) + 1})
    except (OSError, ValueError):
        pass
    _write_state(path, state)

    def alive():
        if not parent:
            return True
        try:
            os.kill(int(parent), 0)
            return True
        except OSError:
            return False

    def update(**kw):
        state.update(kw)
        state["version"] = state.get("version", 0) + 1
        state["written"] = dt.datetime.now().strftime("%-I:%M:%S %p")
        _write_state(path, state)

    trigger = os.path.join(LIVE_DIR, f"replan_{cfg['team_id']}")
    while alive():
        t0 = time.time()
        try:
            if os.path.exists(trigger):
                os.remove(trigger)
                why.append("you asked for a fresh plan")
            if cfg_mtime() != seen_cfg:
                why.append("your Settings changed")
                seen_cfg = cfg_mtime()
                cfg = load_config(args.config)
                if getattr(args, "team", None):
                    cfg["team_id"] = args.team
            if M is None or why or time.time() - last_full > full_every:
                reason = ", ".join(dict.fromkeys(why)) or "regular refresh"
                update(status="updating", message=f"Loading league ({reason})...")
                M = Model(dict(cfg), offline=args.offline).load()
                w = args.week if (args.week and args.week >= M.cur_week) else M.cur_week
                if M.opp_of(w) is None:
                    update(status="error", message=f"No matchup in week {w}.")
                    time.sleep(quick_idle)
                    continue
                bp, ir_notes = M.ir_returns(w, None, keep=args.keep)
                bp = bp if (bp["adds"] or bp["drops"]) else None
                notes = []
                if getattr(M, "fresh_outs", None):
                    notes.append("<b>From injury news:</b> " + "; ".join(
                        f"{M.P[i]['name']}: {t_}" for i, t_ in M.fresh_outs.items()))
                if ir_notes:
                    notes.append("<b>Coming off IR:</b> " + " ".join(n_["text"] for n_ in ir_notes))
                if M.pending.get(M.me):
                    pd_ = M.pending[M.me]
                    nm = lambda ids: ", ".join(M.P[i]["name"] if i in M.P else str(i) for i in ids) or "none"
                    notes.append(f"<b>Moves that start tomorrow:</b> added {nm(pd_['adds'])}; dropped {nm(pd_['drops'])}.")
                inj = injury_table(M)
                # Phase 1: push live scores, win%, chart, days, players & injuries right away before slow planners run
                old_sims = M.cfg["simulations"]
                M.cfg["simulations"] = live_sims
                summ, days, pl, sims, hist, bars = matchup_outputs(M, w, bp, os.path.join(LIVE_DIR, "tmp"), "")
                M.cfg["simulations"] = old_sims
                in_game = any(v.get("state") == "in" for v in (M.live or {}).values())
                wait = quick_game if in_game else quick_idle
                update(status="updating", message="Building move plan...",
                       team=M.teams[M.me]["name"], week=w, opponent=summ["opponent"],
                       win_pct=summ["win_pct"], in_game=in_game, next_in=int(wait),
                       top_html=kpis(summ), hist=hist, bars="",
                       days_html=days_block(summ, days, bars), players_html=tbl(pl),
                       notes_html="".join(f"<p class='note'>{x}</p>" for x in notes),
                       injuries_html=tbl(inj, scroll=True) if len(inj) else "<p>No injuries tracked.</p>")
                # Phase 2: build plans (cap MILP to 6s in live so startup stays responsive)
                hi_, lo_ = float(M.cfg.get("decided_high", 0.95)), float(M.cfg.get("decided_low", 0.05))
                decided_now = (w == M.cur_week) and not (lo_ < (summ["win_pct"] / 100.0) < hi_)
                pr = M.plan(w, args.moves, bp, keep=args.keep)
                pq = (M.plan_milp(w, args.moves, bp, keep=args.keep, time_limit=6)
                      if ensure_solver() else None)
                res = M.rank_moves(w, bp, keep=args.keep, include_bad=False)
                first = max(M.cur_sp, M.week_sps(w)[0])
                ir_today = [n_["text"].replace(f"before {M.label(first + 1)} games", "tonight, after today's games")
                            for n_ in ir_notes if n_["sp"] in (first, first + 1)]
                lead = ir_today + today_moves(M, w, (pq or pr)["steps"], first)
                greedy = today_moves(M, w, pr["steps"], first)
                plan_html = (
                    "<div class='box'><b>Do today</b> (" + ("Integer program" if pq else "Greedy") + "): "
                    + ("<ul>" + "".join(f"<li>{x}</li>" for x in lead) + "</ul>" if lead else "no moves. ")
                    + (("Greedy agrees." if greedy == today_moves(M, w, pq["steps"], first) else
                        f"Greedy would instead: {'; '.join(greedy) or 'make no moves'}.") if pq else "")
                    + "</div>"
                    + "<div class='plans'>"
                    + (f"<div><b>Integer program</b>: win {pq['start']['win'] * 100:.0f}% → {pq['end']['win'] * 100:.0f}%, "
                       f"margin {pq['end']['margin'].mean():+.0f}<ol>"
                       + ("".join(f"<li>{M.move_text(x)}</li>" for x in pq["steps"]) or "<li>No moves.</li>") + "</ol></div>"
                       if pq else "")
                    + f"<div><b>Greedy</b>: win {pr['start']['win'] * 100:.0f}% → {pr['end']['win'] * 100:.0f}%, "
                      f"margin {pr['end']['margin'].mean():+.0f}<ol>"
                    + ("".join(f"<li>{M.move_text(x)} (+{x['gain']:.0f})</li>" for x in pr["steps"]) or "<li>No move clears the bar.</li>")
                    + "</ol></div></div>")
                if decided_now:
                    update(status="updating", message=f"Week {w} is decided; planning week {w + 1}...")
                pa = plan_ahead(M, w, pr["start"]["win"], keep=args.keep, milp_time_limit=6)
                decided_now = not (lo_ < pr["start"]["win"] < hi_)
                if pa:
                    plan_html = plan_ahead_html(M, w, pa) + plan_html.replace("<b>Do today</b>", "<b>This week's plan, for reference</b>")
                mv = moves_df(M, res).head(15) if res.get("ranked") else None
                full = {"plan_html": plan_html, "notes_html": "".join(f"<p class='note'>{x}</p>" for x in notes),
                        "moves_html": tbl(mv) if mv is not None and len(mv) else "<p>No single move clears the bar.</p>",
                        "injuries_html": tbl(inj, scroll=True) if len(inj) else "<p>No injuries tracked.</p>",
                        "full_at": dt.datetime.now().strftime("%-I:%M %p"), "full_reason": reason}
                last_full, why = time.time(), []
                update(status="ok", message="", **full)
                # already rendered fresh matchup_outputs in Phase 1; skip redundant second matchup_outputs this cycle
                end = t0 + wait
                while time.time() < end and alive():
                    if cfg_mtime() != seen_cfg or os.path.exists(trigger):
                        break
                    time.sleep(2)
                continue
            else:
                why = M.refresh_live()
                if why:
                    continue  # re-plan right away
            old_sims = M.cfg["simulations"]
            M.cfg["simulations"] = live_sims
            summ, days, pl, sims, hist, bars = matchup_outputs(M, w, bp, os.path.join(LIVE_DIR, "tmp"), "")
            M.cfg["simulations"] = old_sims
            in_game = any(v.get("state") == "in" for v in (M.live or {}).values())
            wait = quick_game if in_game else quick_idle
            wp = summ["win_pct"] / 100  # re-plan when it crosses the line by a clear margin (not on noise)
            crossed = (not decided_now and (wp >= hi_ + 0.01 or wp <= lo_ - 0.01)) or \
                      (decided_now and lo_ + 0.02 < wp < hi_ - 0.02)
            if w == M.cur_week and crossed:
                why.append("the week's outcome " + ("is now decided" if not decided_now else "is back in doubt"))
                wait = 0
            update(status="ok", message="", team=M.teams[M.me]["name"], week=w, opponent=summ["opponent"],
                   win_pct=summ["win_pct"], in_game=in_game, next_in=int(wait),
                   top_html=kpis(summ), hist=hist, bars="",
                   days_html=days_block(summ, days, bars), players_html=tbl(pl), **full)
        except SystemExit as e:
            update(status="error", message=str(e))
            wait = quick_idle
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            update(status="error", message=f"{type(e).__name__}: {e}. Trying again in a minute.")
            wait, M = 60, None
            why = ["recovering from an error"]
        # sleep in short steps so Settings changes are picked up quickly
        end = t0 + wait
        while time.time() < end and alive():
            if cfg_mtime() != seen_cfg or os.path.exists(trigger):
                break
            time.sleep(2)


def build_plan_from_args(M, args):
    """--activate NAME@M/D and --drop NAME@M/D let you describe planned roster changes."""
    plan = {"adds": [], "drops": []}
    for item in args.activate or []:
        name, day = item.split("@")
        plan["adds"].append({"id": M.find(name), "from": M.date_to_sp(day)})
    for item in args.drop or []:
        name, day = item.split("@")
        plan["drops"].append({"id": M.find(name), "from": M.date_to_sp(day)})
    return plan if (plan["adds"] or plan["drops"]) else None


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="ESPN fantasy basketball model")
    ap.add_argument("command", choices=["setup", "report", "matchup", "streamers", "plan", "need", "player", "trade", "players", "backtest", "accuracy", "live", "tradefinder", "outlook"])
    ap.add_argument("name", nargs="?", help="player name for the 'player' command")
    ap.add_argument("--week", type=int)
    ap.add_argument("--moves", type=int, help="max moves for the plan (default: all moves you have left this week)")
    ap.add_argument("--day", help="M/D for the 'need' command")
    ap.add_argument("--give", nargs="*", default=[])
    ap.add_argument("--get", nargs="*", default=[])
    ap.add_argument("--keep", nargs="*", default=[], help="players the planner must not drop")
    ap.add_argument("--activate", nargs="+", action="extend", help="planned adds/activations, e.g. 'Jaylen Brown@12/14'")
    ap.add_argument("--drop", nargs="+", action="extend", help="planned drops, e.g. 'Jalen Smith@12/14'")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--offline", help="folder of saved ESPN responses to run without internet")
    ap.add_argument("--sims", type=int)
    ap.add_argument("--open", action="store_true", help="open the HTML result in your browser when done")
    ap.add_argument("--next", action="store_true", help="use next week (planned changes apply to it)")
    ap.add_argument("--weeks", nargs="*", type=int, help="weeks to backtest (default: every finished week from 2 on)")
    ap.add_argument("--all-teams", action="store_true", help="backtest every team, not just yours")
    ap.add_argument("--beam", type=int, default=5, help="combination planner: plans kept each round")
    ap.add_argument("--expand", type=int, default=5, help="combination planner: next moves tried per plan")
    ap.add_argument("--html", help="player/trade: also write an HTML page to this path")
    ap.add_argument("--team", type=int, help="plan for another team in the league (team number); default: yours")
    ap.add_argument("--parent", type=int, help="live: stop when this process (the app) exits")
    ap.add_argument("--playoff-weight", type=float, default=1.5, help="tradefinder: how much playoff games count")
    ap.add_argument("--min-get", type=int, help="tradefinder: fewest players to get back per offer")
    ap.add_argument("--max-get", type=int, help="tradefinder: most players to get back per offer")
    ap.add_argument("--min-excess-ratio", type=float, help="tradefinder: min give/get ratio of excess above --excess-floor FPPG")
    ap.add_argument("--excess-floor", type=float, default=30.0, help="tradefinder: FPPG floor for excess ratio (default 30)")
    ap.add_argument("--opp-min-stream", type=int, help="tradefinder: require opponent to keep at least this many streaming spots")
    ap.add_argument("--fetch-history", action="store_true", help="accuracy: download & cache prior NBA seasons for multi-season validation")
    args = ap.parse_args()

    if args.command == "setup":
        setup(args.config)
        return
    if not args.offline and not os.path.exists(args.config) and not (os.environ.get("ESPN_S2") and os.environ.get("ESPN_SWID")):
        sys.exit("No config.json yet. Run setup first (double-click install.command, or: python fantasy_model.py setup).")
    cfg = load_config(args.config)
    if args.team:
        cfg["team_id"] = args.team
    if args.sims:
        cfg["simulations"] = args.sims
    if args.command == "live":
        run_live(cfg, args)
        return
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    outdir = os.path.join(HERE if not os.path.isabs(cfg["output_dir"]) else "", cfg["output_dir"])
    os.makedirs(outdir, exist_ok=True)
    M = Model(cfg, offline=args.offline)
    M.load(history_weeks=(args.weeks or "auto") if args.command == "backtest" else None)
    week = args.week or (M.cur_week + 1 if args.next else M.cur_week)
    base_plan = build_plan_from_args(M, args)
    ir_notes = []
    if args.command not in ("backtest", "accuracy", "setup") and M.opp_of(week) is not None and week >= M.cur_week:
        base_plan, ir_notes = M.ir_returns(week, base_plan, keep=args.keep)
        base_plan = base_plan if (base_plan["adds"] or base_plan["drops"]) else None
        _, opp_ir_notes = M.opp_ir_plan(week)
        ir_notes = ir_notes + opp_ir_notes
        for n_ in ir_notes:
            print("IR:", n_["text"])
    print(f"Loaded {len(M.P)} players. Today is {M.label(M.cur_sp)}, week {M.cur_week}.")

    if args.command == "player":
        p = M.P[M.find(args.name)]
        prof = player_stats_summary(M, p)
        owner = M.teams[p["owner"]]["name"] if p["owner"] else ("Waivers" if p["waivers"] else "Free agent")
        slots = f" · {p['slots']}" if p.get("slots") else ""
        age = f" · age {p['age']}" if p.get("age") else ""
        print(f"\n{p['name']} ({p['abbr']}{slots}{age}) · {owner} · {M.display_status(p)}")
        print(f"Projection {p['mean']:.1f} ± {p['sd']:.1f} (mean SE ±{p.get('mean_se', 0.0):.1f}) | "
              f"80% range {max(0, p['mean'] - 1.2816 * p.get('pred_sd', p['sd'])):.0f}-{p['mean'] + 1.2816 * p.get('pred_sd', p['sd']):.0f} | "
              f"ROS {M.ros(p['id']):+.2f}/g (reg {prof['reg_excess']:.0f}, PO-wt {prof['po_excess']:.0f}, PO {prof['g_r1']}+{prof['g_r2']}g)")
        news_line = getattr(M, "news_info", {}).get(p["id"])
        if news_line:
            print(f"News: {news_line}")
        print("\nCurrent, Recent & Projected Stats:")
        print(prof["splits"].to_string(index=False))
        print("\nProjection Breakdown:")
        print(prof["breakdown"].to_string(index=False))
        if len(prof["schedule"]):
            print("\nUpcoming Schedule (Next 14 Days):")
            print(prof["schedule"].to_string(index=False))
        nxt_sp = next((s_ for s_ in range(M.cur_sp, M.cur_sp + 7) if s_ in M.games.get(p["team"], ())), M.cur_sp)
        vis_tm = [t for t in p["tm"] if t["n_without"] >= 3 or M.p_play(M.P[t["q"]], nxt_sp) <= TM_PRIOR_MIN_P]
        if vis_tm:
            print("\nTeammate Effects:")
            for t in vis_tm:
                q = M.P[t["q"]]
                print(f"  When {t['name']} sits: {t['delta']:+.1f} pts, {t['dmin']:+.1f} min "
                      f"({t['n_without']} games without; {t['name']} is {M.display_status(q)})")
        if len(prof["gamelog"]):
            print("\nLast 10 Games:")
            print(prof["gamelog"].head(10).to_string(index=False))
        if args.html or args.open:
            slug = re.sub(r"[^a-z0-9]+", "_", p["name"].lower()).strip("_")
            path = args.html or os.path.join(outdir, f"player_{slug}_{stamp}.html")
            player_html(M, p, path)
            print(f"\nReport: {path}")
            if args.open:
                webbrowser.open("file://" + os.path.abspath(path))
        return

    if args.command == "tradefinder":
        if not args.give:
            sys.exit("Choose at least one player to trade (--give).")
        r = trade_finder(M, args.give, playoff_weight=args.playoff_weight,
                         min_get=args.min_get, max_get=args.max_get,
                         min_excess_ratio=args.min_excess_ratio,
                         excess_floor=args.excess_floor,
                         opp_min_stream=args.opp_min_stream)
        if len(r["offers"]):
            print(r["offers"].head(20).to_string(index=False))
        path = args.html or os.path.join(outdir, f"tradefinder_{stamp}.html")
        trade_finder_html(M, r, path)
        print(f"Report: {path}")
        if args.open:
            webbrowser.open("file://" + os.path.abspath(path))
        return

    if args.command == "outlook":
        print(f"Running season & playoff outlook ({args.sims or 3000:,} simulations)...", flush=True)
        out = season_outlook(M, n=args.sims or 3000)
        print("\nStandings & All-Play Luck:")
        print(out["standings"].to_string(index=False))
        if len(out["remaining"]):
            print(f"\nRemaining Regular-Season Matchups ({M.teams[M.me]['name']}):")
            print(out["remaining"].to_string(index=False))
        if len(out["championship_equal"]):
            print("\nChampionship Odds (Equal Streaming):")
            print(out["championship_equal"].to_string(index=False))
        if len(out["championship_hist"]):
            print("\nChampionship Odds (Historical Streaming Habits):")
            print(out["championship_hist"].to_string(index=False))
        path = args.html or os.path.join(outdir, f"outlook_{stamp}.html")
        outlook_html(M, out, path)
        print(f"\nReport: {path}")
        if args.open:
            webbrowser.open("file://" + os.path.abspath(path))
        return

    if args.command == "trade":
        t = M.trade(args.give, args.get, playoff_weight=args.playoff_weight)
        df = pd.DataFrame(t["rows"])
        print(df.to_string(index=False))
        if t.get("drops"):
            print(f"Forced drop(s): {', '.join(t['drops'])} (-{t['drop_value']:.0f})")
        if t.get("playoff_games_change") is not None:
            print(f"Playoff games change: {t['playoff_games_change']:+d} (playoff weight {t['playoff_weight']:g}x)")
        if t.get("playoff_fit_delta") is not None:
            print(f"Playoff 10-slot lineup fit: {t['playoff_fit_delta']:+.0f} expected playoff pts")
        print(f"Horizon breakdown: next 3w {t['near_net']:+.0f} | playoffs {t['po_net']:+.0f}")
        print(f"Roster spot value: {t['spot_value']:+.0f}")
        print(f"NET: {t['net']:+.0f} season points ({t['per_game']:+.1f} per game) | 25–75% range: {t['p25']:+.0f} to {t['p75']:+.0f}")
        if t.get("veto_check"):
            print(f"Veto check: {t['veto_check']}")
        if t.get("warnings"):
            print("Alerts:")
            for w_ in t["warnings"]:
                print(f"  - {w_}")
        if args.html:
            trade_html(M, t, args.html)
            print(f"Report: {args.html}")
        return

    if args.command == "players":
        df = M.players_table()
        print(df.head(40).to_string(index=False))
        return

    if args.command == "need":
        sp = M.date_to_sp(args.day) if args.day else M.cur_sp
        r = M.need(sp, week)
        print(f"Current margin {r['current_margin']:+.0f}. Expected {M.label(sp)} margin {r['expected_day_margin']:+.0f}.")
        print(f"After {M.label(sp)} you project {r['after_mean']:+.0f} ± {r['after_sd']:.0f}.")
        for k, v in r["needed"].items():
            print(f"  {k}% win chance needs a {M.label(sp)} margin of {v:+.0f} or better")
        return

    if args.command == "matchup":
        summ, days, players, sims, _, _ = matchup_outputs(M, week, base_plan, outdir, "")
        lt = summ.pop("live_table", None)
        print(json.dumps({k: v for k, v in summ.items() if not k.startswith(("days_", "bars_"))}, indent=1))
        if lt is not None and len(lt):
            print(lt.to_string(index=False))
        print(days.to_string(index=False))
        print(players.to_string(index=False))
        return

    if args.command == "streamers":
        res = M.rank_moves(week, base_plan, keep=args.keep, include_bad=True)
        df = moves_df(M, res)
        print(f"Baseline win {res['baseline']['win'] * 100:.0f}% ({'favored' if res['favored'] else 'underdog'})")
        print(df.head(20).to_string(index=False))
        return

    if args.command == "plan":
        r = M.plan(week, args.moves, base_plan, keep=args.keep)
        print(f"GREEDY (best single move, repeated): win {r['start']['win'] * 100:.0f}% -> {r['end']['win'] * 100:.0f}% | "
              f"margin {r['start']['margin'].mean():+.0f} -> {r['end']['margin'].mean():+.0f}")
        for i, s in enumerate(r["steps"], 1):
            print(f"  {i}. {M.move_text(s)} (+{s['gain']:.0f})")
        b = M.plan_beam(week, args.moves, base_plan, keep=args.keep, beam=args.beam, expand=args.expand)
        print(f"COMBINATION ({b['combos_tested']} combinations simulated): win {b['start']['win'] * 100:.0f}% -> "
              f"{b['best']['win'] * 100:.0f}% | margin {b['start']['margin']:+.0f} -> {b['best']['margin']:+.0f}")
        for i, s in enumerate(b["steps"], 1):
            print(f"  {i}. {M.move_text(s)} (+{s['gain']:.0f})")
        if ensure_solver():
            q = M.plan_milp(week, args.moves, base_plan, keep=args.keep)
            print(f"INTEGER PROGRAM ({q['status']}): win {q['start']['win'] * 100:.0f}% -> {q['end']['win'] * 100:.0f}% | "
                  f"+{q.get('exp_gain', 0):.0f} expected points")
            for i, s in enumerate(q["steps"], 1):
                print(f"  {i}. {M.move_text(s)}")
        return

    if args.command == "accuracy":
        acc = projection_accuracy(M)
        if not acc:
            sys.exit("Not enough games yet.")
        print(acc["baselines"].to_string(index=False))
        print(acc["grid"].head(10).to_string(index=False))
        print(f"Best: half-life {acc['best'][0]}, prior weight {acc['best'][1]} "
              f"({acc['gain']:+.2f} RMSE vs current, t = {acc['t']:.1f}). Recommend change: {acc['recommend']}")
        prior_logs = fetch_history_gamelogs(M) if args.fetch_history else None
        ms = multi_season_accuracy(M, prior_logs=prior_logs)
        if ms:
            print("\nMulti-season validation:")
            print(ms["seasons"].to_string(index=False))
            print(ms["phases"].to_string(index=False))
        print("Reading injury news...", flush=True)
        M.fetch_news()
        print("Replaying past days to check the chance of playing...", flush=True)
        av = availability_rows(M)
        achk = availability_check(av) if len(av) else None
        save_avail_check(achk)
        df_ = pregame_rows(M)
        path = os.path.join(outdir, f"accuracy_{stamp}.html")
        html_report(["<h1>Projection accuracy</h1>", accuracy_html(acc), multi_season_html(ms), shrink_html(M),
                     projection_method_html(M, df_), availability_html(achk, av), b2b_html(M, df_, av),
                     opponent_html(M, df_)], path)
        print(f"In use: projection {_fmt_choice(M.proj_choice)}; opponent matchups {M.opp_on}; back-to-backs "
              f"{M.b2b_on}; chance-of-playing recalibration {bool(achk and achk['helps'])}")
        print(f"Report: {path}")
        if args.open:
            webbrowser.open("file://" + os.path.abspath(path))
        return

    if args.command == "backtest":
        import matplotlib
        matplotlib.use("Agg")
        _setup_fonts()
        import matplotlib.pyplot as plt
        teams = sorted(M.teams) if args.all_teams else [M.me]
        weeks = sorted(M.history)
        print(f"Backtesting weeks {weeks} for {len(teams)} team(s) with {cfg['streamer_simulations'] if not args.sims else args.sims} sims per plan...")
        bt_path = os.path.join(outdir, f"backtest{'_all_teams' if args.all_teams else ''}_{stamp}.html")
        print("Reading injury news...", flush=True)
        M.fetch_news()
        print("Replaying past days to check the chance of playing...", flush=True)
        av = availability_rows(M)
        achk = availability_check(av) if len(av) else None
        save_avail_check(achk)
        M.avail_rows, M.avail_saved = av, achk
        solver = ensure_solver()
        df = run_backtest(M, weeks, teams, sims=args.sims or 2000, beam=args.beam, expand=args.expand, solver=solver)
        if df.empty:
            sys.exit("No finished weeks to backtest.")
        cache = save_stream_cache(M)
        gc = gain_ratio_from(df)
        if str(cfg.get("gain_calibration", "auto")).lower() not in ("off", "false", "no", "0"):
            save_gain_cal(gc, cfg)
        sm = backtest_summary(df)
        summ = pd.DataFrame([v for v in sm.values() if isinstance(v, dict)])
        print(summ.to_string(index=False))
        print(f"Combination beat greedy in {sm['combo_beats_greedy']} weeks, greedy beat combination in "
              f"{sm['greedy_beats_combo']}, tied {sm['ties']}. Actual wins: {sm['actual_wins']} of {len(df)}.")
        gr_by_wk = df.groupby("week")["gain_ratio_used"].first().to_dict() if "gain_ratio_used" in df else {}
        co = run_carryover(M, weeks, teams, gain_ratio_by_week=gr_by_wk, solver=solver)
        if co:
            print("\nCarry-over season replay (living with drops):")
            print(co["summary"].to_string(index=False))
        lab = [f"W{r.week} {str(r.team)[:10]}" for r in df.itertuples()]
        fig, ax = plt.subplots(figsize=(auto_width(len(df), per=0.42), 3.8))
        x = np.arange(len(df))
        bw = 0.16
        ax.bar(x - 2 * bw, df["your_moves_vs_none"].fillna(0), bw, label="Your moves", color="#9AA3AF")
        ax.bar(x - bw, df["greedy_gain_real"], bw, label="Greedy", color="#5B8DEF")
        ax.bar(x, df["combo_gain_real"], bw, label="Combination", color="#F28B50")
        ax.bar(x + bw, df["milp_gain_real"].fillna(0), bw, label="Integer program", color="#3BAA78")
        ax.bar(x + 2 * bw, df["daily_gain_real"].fillna(0), bw, label="Daily re-planning", color="#8E6FD8")
        ax.axhline(0, color="#222", lw=0.8)
        spaced_ticks(ax, fig, x, lab, per_label_in=0.22)
        ax.set_ylabel("Actual points gained vs no moves")
        ax.set_title("Real points added versus keeping the week-one roster")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        chart = img_tag(fig_to_b64(fig), fig)
        plt.close(fig)
        k = lambda m: sm[m]
        gap = sm["avg_lineup_gap"]
        headline = kpi_row([
            ("Your moves added", f"{k('your_moves')['avg_gain_vs_no_moves']:+.0f} / week"),
            ("Greedy added", f"{k('greedy')['avg_gain_vs_no_moves']:+.0f} / week"),
            ("Combination added", f"{k('combo')['avg_gain_vs_no_moves']:+.0f} / week")]
            + ([("Integer program added", f"{k('milp')['avg_gain_vs_no_moves']:+.0f} / week")] if "milp" in sm else [])
            + ([("Daily re-planning added", f"{k('daily')['avg_gain_vs_no_moves']:+.0f} / week")] if "daily" in sm else [])
            + [("Best planner vs your moves", (lambda t: f"{t[0]} {t[1]:+.0f} / week" if not pd.isna(t[1]) else "–")(max(
                ((sm[m]["method"], sm[m]["avg_gain_vs_your_moves"]) for m in ("greedy", "combo", "milp", "daily") if m in sm
                 and not pd.isna(sm[m]["avg_gain_vs_your_moves"])), key=lambda t: t[1], default=("–", np.nan)))),
               ("Points per move (you / greedy / combo / integer / daily)",
                " / ".join("–" if pd.isna(k(m)["pts_per_move"]) else f"{k(m)['pts_per_move']:+.0f}"
                           for m in ("your_moves", "greedy", "combo", "milp", "daily") if m in sm))])
        note = ("<p>Each week is replayed from its first day using only stats available then. Every option is scored "
                "the same way: each day, the 10 highest-projected players who actually played start, using their "
                "real points. Planner pickups fail, as they would have, if another team owned that player that day or he was "
                "still on waivers; failed pickups are counted in the per-week table. Predicted win chances include the "
                "opponent's expected pickups, estimated from earlier weeks only. <b>Integer program</b> is the plan with the most expected points, found exactly by a solver. "
                "<b>Daily re-planning</b> re-solves the integer program every morning with only what was known that day "
                "(stats, injury news, rosters) and makes just that day's moves. <b>No moves</b> keeps the week-one roster. <b>Your moves</b> uses the rosters you really "
                "had each day. Gains are real points per week. <b>Points per move</b> = total points gained ÷ moves made. "
                + (f"Your real ESPN totals averaged {gap:+.0f} versus 'your moves' scored this way; that gap is your "
                   f"actual lineup choices versus starting the top projections. " if not pd.isna(gap) else "")
                + "Brier score measures how well the predicted win chances matched results (lower is better; 0.25 = coin flip).</p>")
        plan_cols = ["week", "team", "greedy_plan", "combo_plan", "milp_plan", "daily_plan", "injuries_from_news"]
        print("Checking projection accuracy...", flush=True)
        acc = projection_accuracy(M)
        html_report([f"<h1>Backtest: planners vs your moves</h1>{headline}{note}", tbl(summ),
                     chart, carryover_html(co), gain_diag_html(df, getattr(M, "pickup_diag", None), gc),
                     accuracy_html(acc), shrink_html(M), projection_method_html(M), availability_html(achk, av),
                     b2b_html(M, None, av), opponent_html(M), "<h2>Every week</h2>",
                     tbl(df.drop(columns=plan_cols[2:]), scroll=True),
                     "<h2>Moves each planner chose</h2>", tbl(df[plan_cols], scroll=True),
                     ("<h2>Points each team adds per week from its own pickups</h2>"
                      "<p>Measured from every team's real day-by-day rosters, scored the same way. The weekly report now "
                      "adds the opponent's share of this to their projected total.</p>"
                      + tbl(pd.DataFrame([{"team": M.teams[int(t)]["name"], "points_per_week": v}
                                          for t, v in sorted(cache["teams"].items(), key=lambda kv: -kv[1])]))) if cache else "", csv_link(df, "backtest.csv", "Download the full backtest table (CSV)")],
                    bt_path)
        print(f"Report: {bt_path}")
        if args.open:
            webbrowser.open("file://" + os.path.abspath(bt_path))
        return

    # ---------------- full report
    sections = [f"<h1>Fantasy model report: week {week}</h1><p>{M.teams[M.me]['name']} · generated {dt.datetime.now():%b %d %Y %H:%M} · "
                f"today is {M.label(M.cur_sp)} (week {M.cur_week}) · replacement level {M.repl:.1f} · {cfg['simulations']:,} simulations</p>"]
    used = [x for x, on in (
        (f"projections use {_fmt_choice(getattr(M, 'proj_choice', 'points'))}", getattr(M, "proj_choice", "points") != "points"),
        ("scoring is scaled by each day's opponent", getattr(M, "opp_on", False)),
        ("scoring is adjusted on the 2nd night of back-to-backs", getattr(M, "b2b_on", False)),
        ("chances of playing are recalibrated from how often players really played", bool(getattr(M, "avail_cal", None))),
        (f"players with little history are pulled toward replacement level ({getattr(M, 'shrink_k', 0)} games' worth)",
         bool(getattr(M, "shrink_k", 0))),
        (f"expected gains are scaled by {getattr(M, 'gain_ratio', 1.0):.2f}, what similar moves really delivered in "
         f"your backtest", getattr(M, "gain_ratio", 1.0) < 0.999),
    ) if on]
    if used:
        sections.append("<p class='note'><b>Tested improvements in use:</b> " + "; ".join(used)
                        + ". Details are in the Projection accuracy report.</p>")
    if getattr(M, "fresh_outs", None):
        sections.append("<p class='note'><b>From injury news</b> (return dates and one-game scratches; "
                        "your own notes in Settings take priority): " + "; ".join(
                            f"{M.P[i]['name']} ({M.teams[M.P[i]['owner']]['name'] if M.P[i]['owner'] in M.teams else 'free agent'}): {t}"
                            for i, t in M.fresh_outs.items()) + ". Add an injury note in Settings to override.</p>")
    pend = M.pending.get(M.me)
    if pend:
        nm = lambda ids: ", ".join(M.P[i]["name"] if i in M.P else str(i) for i in ids) or "none"
        sections.append(f"<p class='note'><b>Moves that start tomorrow</b> (made after today's first game): "
                        f"added {nm(pend['adds'])}; dropped {nm(pend['drops'])}. The plan below already includes them.</p>")
    if ir_notes:
        sections.append("<p class='note'><b>Coming off IR this week:</b> " + " ".join(n_["text"] for n_ in ir_notes)
                        + " Every plan below already includes this.</p>")
    players = M.players_table()
    if week < M.cur_week:
        sys.exit(f"Week {week} is already over. Pick week {M.cur_week} (this week) or later.")
    if M.opp_of(week) is None:
        sys.exit(f"No matchup found for week {week}. The regular season schedule may not go that far.")
    for w in (week,):
        bp = base_plan
        print(f"Simulating week {w}...", flush=True)
        summ, days, pl, sims, hist, bars = matchup_outputs(M, w, bp, outdir, "")
        print("Ranking every add/drop move...", flush=True)
        res = M.rank_moves(w, bp, keep=args.keep, include_bad=True)
        mv = moves_df(M, res)
        print("Building the greedy plan...", flush=True)
        pr = M.plan(w, args.moves, bp, keep=args.keep)
        pq = None
        if ensure_solver():
            print("Solving the integer program...", flush=True)
            pq = M.plan_milp(w, args.moves, bp, keep=args.keep)
        print("Testing move combinations...", flush=True)
        pb = M.plan_beam(w, args.moves, bp, keep=args.keep, beam=args.beam, expand=args.expand)
        steps_b = "".join(f"<li>{M.move_text(s)} (+{s['gain']:.0f} expected)</li>" for s in pb["steps"]) or "<li>No moves.</li>"
        fa = M.streamer_table(w)
        steps = "".join(f"<li>{M.move_text(s)} (+{s['gain']:.0f} expected)</li>" for s in pr["steps"]) or "<li>No move clears the bar.</li>"
        # today's moves only: the plan is re-made every morning with the latest news
        first = max(M.cur_sp, M.week_sps(w)[0])
        def today(steps):
            out, pairs = [], set()
            for s_ in steps or []:
                txt = None
                if s_["from"] == first:
                    txt = M.move_text(s_)
                    if w != M.cur_week:
                        txt = txt.replace(f"after {M.label(first - 1)} games", f"before {M.label(first)} games")
                elif s_["from"] == first + 1 and w == M.cur_week:
                    txt = M.move_text(s_).replace(f"after {M.label(first)} games", "tonight, after today's games")
                if txt:
                    out.append(txt)
                    pairs.add((s_["add"], s_.get("drop")))
            return out, pairs
        (t_q, p_q), (t_g, p_g) = (today(pq["steps"]) if pq else (None, None)), today(pr["steps"])
        lead, lead_name = (t_q, "Integer program") if pq else (t_g, "Greedy")
        ir_today = [n_["text"].replace(f"before {M.label(first + 1)} games", "tonight, after today's games")
                    for n_ in ir_notes if n_["sp"] in (first, first + 1)]
        lead = ir_today + list(lead or [])
        when = "today" if w == M.cur_week else f"before week {w} starts ({M.label(first)})"
        box = (f"<div style='background:#eaf7ee;border:1px solid #9fd5ad;border-radius:8px;padding:10px 14px;margin:12px 0'>"
               f"<b>Do {when}</b> ({lead_name}): "
               + ("<ul style='margin:6px 0'>" + "".join(f"<li>{x}</li>" for x in lead) + "</ul>" if lead else "no moves. ")
               + (f"Greedy agrees. " if pq and p_g == p_q else
                  (f"Greedy would instead: {'; '.join(t_g) or 'make no moves'}. " if pq else ""))
               + ("Run the report again tomorrow morning: " if w == M.cur_week else "Run it again that morning: ")
               + "later moves get re-planned with the newest injury news. "
                 "The backtest compares this daily approach with planning once per week.</div>")
        pa = plan_ahead(M, w, pr["start"]["win"], keep=args.keep)
        if pa:
            box = plan_ahead_html(M, w, pa) + box.replace("<b>Do today</b>", "<b>This week's plan, for reference</b>")
        sections.append(
            f"<h2>Week {w} vs {summ['opponent']}</h2>{kpis(summ)}{box}"
            f"<img src='data:image/png;base64,{hist}' style='width:750px;max-width:100%'>"
            + days_block(summ, days, bars)
            + (f"<h3>Plans (up to {pr['moves']} moves, the number you have left)</h3>" if M.move_limit(w)
               else f"<h3>Plans (up to {pr['moves']} moves; your league has no limit)</h3>")
            + "<div style='display:flex;gap:24px;flex-wrap:wrap'>"
            + f"<div style='flex:1;min-width:320px'><b>Greedy</b> (best single move, repeated): win {pr['start']['win'] * 100:.0f}% → {pr['end']['win'] * 100:.0f}%, margin {pr['end']['margin'].mean():+.0f}<ol>{steps}</ol></div>"
            + f"<div style='flex:1;min-width:320px'><b>Combination</b> ({pb['combos_tested']} combinations simulated): win {pb['start']['win'] * 100:.0f}% → {pb['best']['win'] * 100:.0f}%, margin {pb['best']['margin']:+.0f}<ol>{steps_b}</ol></div>"
            + (f"<div style='flex:1;min-width:320px'><b>Integer program</b> (most expected points, solved exactly): win {pq['start']['win'] * 100:.0f}% → {pq['end']['win'] * 100:.0f}%, margin {pq['end']['margin'].mean():+.0f}, +{pq.get('exp_gain', 0):.0f} expected points<ol>"
               + ("".join(f"<li>{M.move_text(s_)}</li>" for s_ in pq["steps"]) or "<li>No moves.</li>") + "</ol></div>" if pq else "")
            + "</div>"
            + "<h3>Your players this week (simulated points)</h3>" + tbl(pl)
            + f"<h3>Single moves ranked ({'favored: ties go to steadier players' if res['favored'] else 'underdog: ties go to higher ceilings'})</h3>"
            + tbl(mv, scroll=True)
            + "<h3>Free agents with games left this week</h3>" + tbl(fa, scroll=True)
            + "<p>" + csv_link(sims, f"simulations_week{w}.csv", f"Download all {len(sims):,} week {w} simulations (CSV)")
            + " · " + csv_link(mv, f"moves_week{w}.csv", "all moves (CSV)")
            + " · " + csv_link(fa, f"free_agents_week{w}.csv", "all free agents (CSV)") + "</p>")
    inj = injury_table(M)
    if len(inj):
        sections.append("<h2>Injuries</h2><p class='note'>Every injured or sidelined player that's rostered or projected "
                        "at 25+ (yours first). Add an injury note in Settings to change how one is treated.</p>"
                        + tbl(inj, scroll=True) + "<p>" + csv_link(inj, "injuries.csv", "Download injuries (CSV)") + "</p>")
    sections.append("<h2>All players</h2><p class='note'>Filter <b>proj_vs_season</b> or <b>vor_vs_season</b> with "
                    "<code>&gt;0</code> to see players projected above their season average. <b>hold_vs_stream_wk</b> "
                    "(pts/wk) compares holding a player against turning that roster slot into your next streaming spot "
                    "with diminishing returns (<b>&gt;0</b> = hold/trade, <b>&lt;0</b> = better to stream; <b>stream_bar_ppg</b> "
                    "is the break-even PPG at that slot).</p>" + tbl(players, scroll=True)
                    + "<p>" + csv_link(players, "players.csv", "Download all players (CSV)") + "</p>")
    who = ""
    if args.team:  # a report for another team says so in its file name
        who = re.sub(r"[^\w .-]", "", M.teams[M.me]["name"]).strip().replace(" ", "_")[:30] + "_"
    html_path = os.path.join(outdir, f"report_week{week}_{who}{stamp}.html")
    html_report(sections, html_path)
    print(f"Report: {html_path}")
    if args.open:
        webbrowser.open("file://" + os.path.abspath(html_path))


if __name__ == "__main__":
    main()
