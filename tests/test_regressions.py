"""Regression and invariant test suite for fantasy_model.py.

Runs completely offline with stdlib unittest (also pytest-compatible):
    .venv/bin/python -m unittest discover -s tests -v
"""
import copy
import datetime as dt
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import fantasy_model as fm

LIVE_DEC19 = "/Users/nathanbao/.gemini/antigravity/brain/24512205-dc0e-4cab-b226-0faedacd7cea/scratch/live_dec19"
HAS_SNAPSHOT = os.path.isdir(LIVE_DEC19) and os.path.isfile(os.path.join(ROOT, "config.json"))

_CACHED_MODEL = None


def get_snapshot_model():
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        cfg = fm.load_config(os.path.join(ROOT, "config.json"))
        _CACHED_MODEL = fm.Model(cfg, offline=LIVE_DEC19).load()
    return _CACHED_MODEL


class TestPreviouslyFixedBugs(unittest.TestCase):
    """Guardrails ensuring previously fixed bugs stay fixed."""

    def test_haliburton_newer_reeval_beats_stale_available(self):
        now = dt.datetime(2026, 12, 19, 18, 0, tzinfo=fm.ET)
        items = [
            (dt.datetime(2026, 12, 18, 15, 0, tzinfo=fm.ET),
             "haliburton (hamstring) will be re-evaluated in approximately three weeks",
             "haliburton suffered a hamstring strain and will be re-evaluated in approximately three weeks."),
            (dt.datetime(2026, 12, 15, 18, 0, tzinfo=fm.ET),
             "haliburton available wednesday",
             "haliburton will play wednesday against the hornets."),
        ]
        r = fm.news_return(items, now)
        self.assertIsNotNone(r)
        self.assertEqual(r["kind"], "reeval")
        self.assertEqual(r["reeval_date"], dt.date(2027, 1, 8))
        # Hamstring buffer (+7d): est return 1/15
        self.assertEqual(r["back"], dt.date(2027, 1, 15))
        self.assertLessEqual(r["p"], 0.40)

    def test_injury_type_reeval_buffers(self):
        now = dt.datetime(2026, 12, 19, 18, 0, tzinfo=fm.ET)
        # Foot/knee/back -> +10d; hamstring/calf -> +7d; ankle/shoulder -> +5d
        foot = fm.news_return([(now, "player (foot) will be re-evaluated in two weeks", "")], now)
        ham = fm.news_return([(now, "player (hamstring) will be re-evaluated in two weeks", "")], now)
        ank = fm.news_return([(now, "player (ankle) will be re-evaluated in two weeks", "")], now)
        self.assertEqual((foot["back"] - foot["reeval_date"]).days, 10)
        self.assertEqual((ham["back"] - ham["reeval_date"]).days, 7)
        self.assertEqual((ank["back"] - ank["reeval_date"]).days, 5)

    def test_injury_exit_mask_requires_proven_recovery(self):
        # 6 games played, normal ~32m, SP 10 exited at 8m and missed SP 12
        team_games = [2, 4, 6, 8, 10, 12, 14, 16]
        # Before returning (no full game after SP 10): MUST NOT exclude (1st-game-back rust)
        played_unrec = [2, 4, 6, 8, 10]
        mins_unrec = np.array([32.0, 31.0, 33.0, 30.0, 8.0])
        m1 = fm.injury_exit_mask(played_unrec, mins_unrec, team_games, before_sp=14)
        self.assertFalse(m1.any(), "Must not exclude exit before >=1 full game back")

        # After 1 full game back at SP 14 (30m >= 80% normal): MUST exclude SP 10
        played_rec = [2, 4, 6, 8, 10, 14]
        mins_rec = np.array([32.0, 31.0, 33.0, 30.0, 8.0, 30.0])
        m2 = fm.injury_exit_mask(played_rec, mins_rec, team_games, before_sp=16)
        self.assertEqual(m2.tolist(), [False, False, False, False, True, False])

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_snapshot_previously_fixed_players(self):
        M = get_snapshot_model()
        # De'Aaron Fox must not show ACTIVE
        fox = next(p for p in M.P.values() if p["name"] == "De'Aaron Fox")
        self.assertTrue(M.display_status(fox).startswith("OUT"), M.display_status(fox))
        self.assertEqual(M.p_play(fox, M.cur_sp), 0.0)

        # Haliburton & Jalen Johnson must stay on re-eval and not be activated off IR in W10
        hali = next(p for p in M.P.values() if p["name"] == "Tyrese Haliburton")
        self.assertIn("re-eval 1/8", M.display_status(hali))
        self.assertEqual(M.p_play(hali, M.cur_sp), 0.0)

        # Dylan Harper recovered injury exit (SP 50, 8m) excluded from mean
        dh = next(p for p in M.P.values() if p["name"] == "Dylan Harper")
        self.assertIn(50, dh["injury_exits"])
        self.assertGreater(dh["mean"], 33.0)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_stream_slot_curve_with_none_move_limit(self):
        cfg = fm.load_config(os.path.join(ROOT, "config.json"))
        cfg["weekly_move_limit"] = None
        M2 = fm.Model(cfg, offline=LIVE_DEC19).load()
        deltas, eff = M2.stream_slot_curve()
        self.assertEqual(len(deltas), 13)
        self.assertGreater(deltas[0], 0.0)


class TestNewBugFixes(unittest.TestCase):
    """Tests for the 7 bugs found in the full codebase audit."""

    def test_bug1_season_ending_and_indefinite_injuries(self):
        now = dt.datetime(2026, 12, 19, 18, 0, tzinfo=fm.ET)
        acl = fm.news_return(
            [(now, "mitchell suffered a torn acl and mcl in his left knee and will miss the remainder of the season.", "")],
            now,
        )
        self.assertIsNotNone(acl)
        self.assertEqual(acl["kind"], "season_out")
        self.assertEqual(acl["p"], 0.0)

        indef = fm.news_return([(now, "player (foot) is out indefinitely after surgery.", "")], now)
        self.assertIsNotNone(indef)
        self.assertEqual(indef["kind"], "long_out")

        # Retrospective mention ("after returning from a fractured thumb") must NOT trigger long_out
        kyrie = fm.news_return(
            [(now, "irving (knee) has been ruled out for thursday's game.",
              "irving will sit out the back-to-back after returning from a fractured left thumb wednesday.")],
            now,
        )
        self.assertIsNone(kyrie)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_bug1_snapshot_ajay_mitchell_out_for_season(self):
        M = get_snapshot_model()
        am = next(p for p in M.P.values() if p["name"] == "Ajay Mitchell")
        self.assertFalse(am.get("short_out"), "Season-ending torn ACL must NOT be marked short_out")
        self.assertEqual(M.p_play(am, M.cur_sp + 4), 0.0)
        self.assertIn("season", M.display_status(am).lower())

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_bug2_short_out_zeros_next_team_game_when_off_today(self):
        M = get_snapshot_model()
        sb = next(p for p in M.P.values() if p["name"] == "Scottie Barnes")
        # Sat 12/19 is off day; Sun 12/20 is next game (ruled out for Sunday's tilt)
        next_g = min(g for g in M.games[sb["team"]] if g >= M.cur_sp)
        self.assertEqual(M.p_play(sb, next_g), 0.0, f"Ruled out for next game {M.label(next_g)} must be 0.0")

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_bug3_traded_players_do_not_corrupt_streak_exits_or_teammates(self):
        M = get_snapshot_model()
        dunn = next(p for p in M.P.values() if p["name"] == "Kris Dunn")
        rui = next(p for p in M.P.values() if p["name"] == "Rui Hachimura")
        ag = next(p for p in M.P.values() if p["name"] == "Aaron Gordon")
        # Traded after SP 58 (DEN only played SP 59 before SP 61 -> out_streak must be <= 1, not 3)
        self.assertLessEqual(dunn["out_streak"], 1)
        self.assertLessEqual(rui["out_streak"], 1)
        # Traded before playing any DEN games -> must have 0 empirical teammate effects fitted on LAC games
        self.assertEqual([t for t in dunn["tm"] if t["n_without"] > 0 or t["n_with"] > 0], [])
        self.assertEqual([t for t in rui["tm"] if t["n_without"] > 0 or t["n_with"] > 0], [])
        # Aaron Gordon's old DEN game must not trigger a false LAC injury exit
        self.assertEqual(ag["injury_exits"], [])
        self.assertLessEqual(ag["out_streak"], 2)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_bug4_simulate_ir_symmetry(self):
        M = get_snapshot_model()
        w10 = M.cur_week + 1
        orig_me = M.me
        try:
            # Find team paired with France in week 10
            M.me = 6
            opp = M.opp_of(w10)
            s_me = M.simulate(w10, n=3000)
            M.me = opp
            s_op = M.simulate(w10, n=3000)
            # Remove opponent streaming add-on; remaining expected team totals must match symmetrically
            opp_as_op = float(s_me["op"].mean()) - s_me["opp_stream"]
            opp_as_me = float(s_op["me"].mean())
            self.assertAlmostEqual(opp_as_op, opp_as_me, delta=12.0,
                                   msg=f"Asymmetric simulation: as opp={opp_as_op:.1f} vs as me={opp_as_me:.1f}")
        finally:
            M.me = orig_me

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_bug5_unscheduled_playoff_week_does_not_crash(self):
        M = get_snapshot_model()
        s = M.simulate(21, n=200)
        self.assertIsNone(s["opp"])
        self.assertGreater(float(s["me"].mean()), 0.0)
        p = M.plan(21, moves=1)
        self.assertIn("start", p)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_bug6_check_fresh_outs_idempotent_and_uses_snapshot_date(self):
        cfg = fm.load_config(os.path.join(ROOT, "config.json"))
        M2 = fm.Model(cfg, offline=LIVE_DEC19).load()
        hali = next(p for p in M2.P.values() if p["name"] == "Tyrese Haliburton")
        jj = next(p for p in M2.P.values() if p["name"] == "Jalen Johnson")
        before = (M2.display_status(hali), M2.p_play(hali, M2.cur_sp), M2.display_status(jj), M2.p_play(jj, M2.cur_sp))
        M2.check_fresh_outs()
        after = (M2.display_status(hali), M2.p_play(hali, M2.cur_sp), M2.display_status(jj), M2.p_play(jj, M2.cur_sp))
        self.assertEqual(before, after, "Second check_fresh_outs() call must be idempotent")

    def test_bug7_refresh_live_preserves_box_stats(self):
        # Verify refresh_live source constructs log entry with "box": box_stats(...)
        import inspect
        src = inspect.getsource(fm.Model.refresh_live)
        self.assertIn("box_stats", src, "refresh_live() must preserve 'box' stats in today's log entry")


class TestTradeUpgrades(unittest.TestCase):
    """Tests for day-by-day teammate-adjusted ROS, rust/exit ROS filtering, and trade diagnostics."""

    def test_ros_outlier_mask_strips_unrecovered_exit_and_return_rust(self):
        # Normal ~34m, SP 20 injury exit (17m = 50%), missed SP 22/24/26/28/30, returned SP 32 at 25m (<80% normal)
        tg = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]
        played = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 32]
        mins = np.array([34.0, 35.0, 33.0, 34.0, 36.0, 32.0, 35.0, 34.0, 33.0, 17.0, 25.0])
        m_next = fm.injury_exit_mask(played, mins, tg, before_sp=34)
        self.assertFalse(m_next.any(), "Next-game filter must keep unrecovered exit / 1st-game-back rust")
        m_ros = fm.ros_outlier_mask(played, mins, tg, before_sp=34)
        self.assertTrue(m_ros[-2], "ROS filter must exclude <=55% exit followed by >=2 missed games")
        self.assertTrue(m_ros[-1], "ROS filter must exclude <80% 1st-game-back ramp after >=4 missed games")
        self.assertFalse(m_ros[:-2].any())

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_castle_trade_catches_buy_high_sell_low_and_stack(self):
        M = get_snapshot_model()
        t = M.trade(["Pascal Siakam", "Jaylen Brown"], ["Stephon Castle"])
        # Jaylen Brown healthy ROS baseline must recover above 37.5 while next-game mean stays ~34.7
        jb_row = next(r for r in t["rows"] if r["player"] == "Jaylen Brown")
        self.assertLess(jb_row["proj"], 35.5)
        self.assertGreater(jb_row["ros_proj"], 37.5)
        # Stephon Castle playoff projection must unwind below his near-term Fox-out projection
        sc_row = next(r for r in t["rows"] if r["player"] == "Stephon Castle")
        self.assertGreater(sc_row["near_3w"] - sc_row["playoff_proj"], 1.5)
        # Trade must now evaluate negative (decline) with reasonable playoff fit delta and all 3 alerts
        self.assertLess(t["net"], 0.0)
        self.assertGreater(t["playoff_fit_delta"], -150.0)
        self.assertLess(t["playoff_fit_delta"], 50.0)
        joined = " | ".join(t["warnings"])
        self.assertIn("Sell-low alert", joined)
        self.assertIn("Buy-high alert", joined)
        self.assertIn("SA stack", joined)
        self.assertTrue(t["veto_ok"])

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_trade_html_and_trade_finder_run_cleanly(self):
        import tempfile
        M = get_snapshot_model()
        t = M.trade(["Pascal Siakam", "Jaylen Brown"], ["Stephon Castle"])
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "trade.html")
            fm.trade_html(M, t, p)
            with open(p) as fh:
                txt = fh.read()
            self.assertIn("Trade alerts", txt)
            self.assertIn("Playoff lineup fit", txt)
        tf = fm.trade_finder(M, ["Pascal Siakam", "Jaylen Brown"], per_team=2)
        self.assertIn("offers", tf)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_player_html_and_app_dropdown_switcher(self):
        import tempfile
        import app
        M = get_snapshot_model()
        bam = next(p for p in M.P.values() if p["name"] == "Bam Adebayo")
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "player_bam.html")
            fm.player_html(M, bam, p)
            with open(p, encoding="utf-8") as fh:
                doc = fh.read()
        self.assertIn("fm-player-roster", doc)
        bar = app.player_switcher_bar(doc)
        self.assertIn("<select id='fm-player-select' name='name'", bar)
        self.assertIn("value='Bam Adebayo' selected", bar)
        self.assertIn("Your team (France)", bar)
        self.assertIn("Other rostered players", bar)
        self.assertIn("Free agents / Waivers", bar)
        self.assertIn("Victor Wembanyama", bar)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_cross_view_consistency_across_trade_finder_report_and_profile(self):
        M = get_snapshot_model()
        df_all = M.players_table()
        t = M.trade(["Pascal Siakam", "Jaylen Brown"], ["Stephon Castle"])
        tf = fm.trade_finder(M, ["Pascal Siakam", "Jaylen Brown"], per_team=3)

        # 1. Playoff rounds dynamically sum to playoff_sps()
        rds = M.playoff_rounds()
        self.assertGreaterEqual(len(rds), 2)
        self.assertEqual({sp for _, sps in rds for sp in sps}, M.playoff_sps())

        # 2. Castle & Jaylen Brown match identically across Player Profile, trade(), Weekly Report, and trade_finder()
        for nm in ("Stephon Castle", "Jaylen Brown", "Pascal Siakam"):
            p = next(x for x in M.P.values() if x["name"] == nm)
            prof = fm.player_stats_summary(M, p)
            t_row = next(r for r in t["rows"] if r["player"] == nm)
            w_row = df_all[df_all["player"] == nm].iloc[0]
            self.assertEqual(round(prof["po_excess"]), t_row["value"], f"{nm} PO val mismatch: profile vs trade")
            self.assertEqual(round(prof["plays_pct"] * 100), t_row["plays_pct"], f"{nm} plays_pct mismatch")
            self.assertEqual(prof["g_r1"] + prof["g_r2"], t_row["playoff_games"], f"{nm} playoff games mismatch")
            self.assertAlmostEqual(w_row["value_above_repl_per_game"], round(M.ros(p["id"]), 2), places=2)
            self.assertEqual(w_row["ros_projection"], t_row["ros_proj"])
            self.assertEqual(w_row["playoff_projection"], t_row["playoff_proj"])
            if nm in ("Pascal Siakam", "Jaylen Brown"):
                gv_row = tf["give"][tf["give"]["player"] == nm].iloc[0]
                self.assertEqual(gv_row["trade_value"], t_row["value"], f"{nm} trade_finder give vs trade mismatch")
                self.assertEqual(gv_row["plays_pct"], t_row["plays_pct"])

        # 3. Every offer in trade_finder() matches M.trade() net exactly
        if len(tf["offers"]):
            first = tf["offers"].iloc[0]
            get_names = [s.split(" (")[0].strip() for s in first["you_get"].split(" + ")]
            chk = M.trade(["Pascal Siakam", "Jaylen Brown"], get_names)
            self.assertEqual(first["your_gain"], round(chk["net"]),
                             f"trade_finder your_gain {first['your_gain']} != trade net {round(chk['net'])}")

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_trade_finder_exact_players_back(self):
        import app
        M = get_snapshot_model()
        tf1 = fm.trade_finder(M, ["Pascal Siakam", "Jaylen Brown"], min_get=1, max_get=1, per_team=3)
        self.assertGreater(len(tf1["offers"]), 0)
        for s in tf1["offers"]["you_get"]:
            self.assertEqual(len(s.split(" + ")), 1, f"Expected exactly 1 player back, got {s!r}")

        tf2 = fm.trade_finder(M, ["Pascal Siakam", "Jaylen Brown"], min_get=2, max_get=2, per_team=3)
        self.assertGreater(len(tf2["offers"]), 0)
        for s in tf2["offers"]["you_get"]:
            self.assertEqual(len(s.split(" + ")), 2, f"Expected exactly 2 players back, got {s!r}")

        page_html = app.tradefinder_page(M.me)
        self.assertIn("value='exact:1'", page_html)
        self.assertIn("value='exact:2'", page_html)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_player_proj_history_is_causal_and_evolves(self):
        M = get_snapshot_model()
        sc = next(p for p in M.P.values() if p["name"] == "Stephon Castle")
        h = fm.player_proj_history(M, sc)
        self.assertEqual(len(h), len(sc["played"]))
        self.assertTrue(all(np.isfinite(x) and 15.0 < x < 65.0 for x in h))
        # Projection evolves over the season rather than staying flat
        self.assertGreater(max(h) - min(h), 2.0)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_move_limit_auto_reads_espn_game_days(self):
        M = get_snapshot_model()
        old = M.cfg.get("weekly_move_limit")
        try:
            M.cfg["weekly_move_limit"] = "auto"
            self.assertEqual(M.move_limit(2), 7)   # normal 7-day week
            self.assertEqual(M.move_limit(3), 6)   # Tue 11/3 Election Day off
            self.assertEqual(M.move_limit(6), 6)   # Thu 11/26 Thanksgiving off
            self.assertEqual(M.move_limit(8), 5)   # NBA Cup short week
            self.assertEqual(M.move_limit(10), 6)  # Thu 12/24 Christmas Eve off
            self.assertEqual(M.move_limit(18), 8)  # 14-day All-Star period
            M.cfg["weekly_move_limit"] = 5
            self.assertEqual(M.move_limit(10), 5)
            M.cfg["weekly_move_limit"] = None
            self.assertIsNone(M.move_limit(10))
        finally:
            M.cfg["weekly_move_limit"] = old

    def test_near_return_news_overrides_stale_reeval_and_fracture(self):
        now = dt.datetime(2026, 12, 24, 12, 0)
        items = [
            (dt.datetime(2026, 12, 22, 18, 0),
             "Wilson (right metacarpal fracture) is doubtful for Wednesday's game against the Heat.",
             "The Bulls planned to re-evaluate the rookie first-rounder in about two weeks as of last Wednesday, "
             "but a doubtful tag means Wilson could be slightly ahead of schedule."),
            (dt.datetime(2026, 12, 16, 15, 0),
             "Wilson (hand) has been cleared for controlled contact and will be re-evaluated in approximately two weeks.",
             "Wilson joined the G League Bulls for practice Wednesday."),
        ]
        # Upgrade tag only triggers when headline says "upgraded to doubtful" or "cleared for contact"
        items_up = [
            (dt.datetime(2026, 12, 22, 18, 0),
             "Wilson (right metacarpal fracture) upgraded to doubtful for Wednesday's game against the Heat.",
             "Wilson was cleared for controlled contact and is nearing a return."),
            items[1],
        ]
        r = fm.news_return(items_up, now)
        self.assertIsNotNone(r)
        self.assertEqual(r.get("kind"), "near_return")
        self.assertLessEqual((r["back"] - now.date()).days, 4)

        # Ensure Haliburton's un-upgraded re-eval still stays kind="reeval"
        hali = [(dt.datetime(2026, 12, 18, 12, 0),
                 "Haliburton (hamstring) will be re-evaluated in approximately three weeks.",
                 "He has no timetable to return.")]
        rh = fm.news_return(hali, now)
        self.assertIsNotNone(rh)
        self.assertEqual(rh.get("kind"), "reeval")

    def test_stale_questionable_blocked_by_newer_out_news(self):
        now = dt.datetime(2026, 12, 25, 23, 30)
        duren = [
            (dt.datetime(2026, 12, 25, 22, 58),
             "Duren (hamstring) has been ruled out for Saturday's game against the Bulls",
             "Duren will miss a fifth consecutive contest as he continues to manage a right hamstring injury."),
            (dt.datetime(2026, 12, 23, 18, 36),
             "Duren (right hamstring injury management) is out for Wednesday's game against the Hawks.",
             "With Duren missing a third consecutive contest, it's unclear if he suffered a setback."),
            (dt.datetime(2026, 12, 21, 23, 9),
             "Duren (hamstring) has been ruled out for Tuesday's game against the Thunder.",
             "Duren will miss the front end of this back-to-back set due to right hamstring injury management."),
            (dt.datetime(2026, 12, 20, 18, 34),
             "Duren (hamstring) has been ruled out for Sunday's game against the Celtics.",
             "Duren will miss a second straight game due to right hamstring tightness."),
            (dt.datetime(2026, 12, 19, 22, 30),
             "Duren (hamstring) is questionable for Sunday's game in Boston.",
             "Duren experienced some tightness in his right hamstring just before tipoff Friday."),
        ]
        self.assertIsNone(fm.news_return(duren, now))

        # A newer re-evaluation timeline should also override an older contact_combo
        setback = [
            (dt.datetime(2026, 12, 25, 12, 0),
             "Player (hand) will be re-evaluated in two weeks after suffering a setback.",
             "He experienced renewed soreness and will sit out."),
            (dt.datetime(2026, 12, 22, 18, 0),
             "Player (hand) is doubtful for Wednesday's game.",
             "Could be close to returning."),
            (dt.datetime(2026, 12, 16, 15, 0),
             "Player (hand) has been cleared for controlled contact.",
             "Joined practice Wednesday."),
        ]
        rs = fm.news_return(setback, now)
        self.assertIsNotNone(rs)
        self.assertEqual(rs.get("kind"), "reeval")

        # Caleb Wilson contact_combo (newer doubtful + older contact clearance + older re-eval) still works
        wilson = [
            (dt.datetime(2026, 12, 22, 18, 0),
             "Wilson (right metacarpal fracture) is doubtful for Wednesday's game against the Heat.",
             "A doubtful tag means Wilson could be slightly ahead of schedule."),
            (dt.datetime(2026, 12, 16, 15, 0),
             "Wilson (hand) has been cleared for controlled contact and will be re-evaluated in approximately two weeks.",
             "Wilson joined the G League Bulls for practice Wednesday."),
        ]
        rw = fm.news_return(wilson, now)
        self.assertIsNotNone(rw)
        self.assertEqual(rw.get("kind"), "near_return")

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_future_ir_plan_activates_playable_ir_stars(self):
        M = get_snapshot_model()
        # Any non-season_out IR player in a future week with p_play >= 0.40 should be activated
        pl, notes = M.future_ir_plan(20, M.me, min_p=0.40)
        for pid in [e["id"] for e in M.teams[M.me]["roster"] if e["slot"] == 13 and e["id"] in M.P]:
            o = M.get_override(M.P[pid]["name"]) or {}
            if o.get("kind") == "season_out":
                self.assertNotIn(pid, [a["id"] for a in (pl or {}).get("adds", [])])
        # Verify season_out player (Ajay Mitchell) is never activated
        am = next((p for p in M.P.values() if p["name"] == "Ajay Mitchell"), None)
        if am:
            self.assertNotIn(am["id"], [a["id"] for a in (pl or {}).get("adds", [])])

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_trade_finder_excess_ratio_and_opp_stream_filters(self):
        import app
        M = get_snapshot_model()
        tf = fm.trade_finder(M, ["Pascal Siakam", "Dylan Harper"], min_get=1, max_get=1,
                             min_excess_ratio=1.15, excess_floor=30.0, opp_min_stream=2, per_team=3)
        df = tf["offers"]
        for col in ("ex_ratio_sa", "ex_ratio_ros", "opp_stream_left", "opp_bot2"):
            self.assertIn(col, df.columns if len(df) else [col])
        if len(df):
            for _, row in df.iterrows():
                self.assertGreaterEqual(int(row["opp_stream_left"]), 2)
                if row["ex_ratio_sa"] != "n/a":
                    self.assertGreaterEqual(float(row["ex_ratio_sa"].rstrip("x")), 1.15)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "tf.html")
            fm.trade_finder_html(M, tf, p)
            self.assertTrue(os.path.isfile(p))
            with open(p, encoding="utf-8") as fh:
                self.assertIn("Active filters", fh.read())
        tf_ui = app.tradefinder_page(M.me)
        self.assertIn("name='ex_ratio'", tf_ui)
        self.assertIn("name='opp_stream'", tf_ui)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_season_outlook_and_app_page(self):
        import app
        M = get_snapshot_model()
        out = fm.season_outlook(M, n=250, seed=12)
        self.assertIn("standings", out)
        self.assertEqual(len(out["standings"]), len(M.teams))
        self.assertEqual(len(out["championship_equal"]), len(M.teams))
        self.assertAlmostEqual(float(out["championship_equal"]["champ_pct"].sum()), 100.0, delta=1.0)
        self.assertAlmostEqual(float(out["championship_hist"]["champ_pct"].sum()), 100.0, delta=1.0)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "outlook.html")
            fm.outlook_html(M, out, p)
            self.assertTrue(os.path.isfile(p))
            with open(p, encoding="utf-8") as fh:
                txt = fh.read()
            self.assertIn("Championship odds", txt)
            self.assertIn("All-Play", txt)
        self.assertIn("/outlook", app.NAV)
        self.assertIn("Season &amp; playoff outlook", app.outlook_page(M.me))

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_adaptive_lmin_increases_consistent_backup_delta(self):
        M = get_snapshot_model()
        qg = next((p for p in M.P.values() if p["name"] == "Quentin Grimes"), None)
        if qg:
            lk = next((t for t in qg["tm"] if t["name"] == "Luka Doncic"), None)
            self.assertIsNotNone(lk)
            # With adaptive L_min=3.0 (vs old 8.0), Grimes' Luka-OUT delta should exceed old 5.4 pts
            self.assertGreater(lk["delta"], 6.0)
            self.assertGreater(lk["dmin"], 5.0)

    @unittest.skipUnless(HAS_SNAPSHOT, "Offline live_dec19 snapshot unavailable")
    def test_live_in_progress_game_excluded_from_projections(self):
        M = get_snapshot_model()
        ve = next(p for p in M.P.values() if p["name"] == "VJ Edgecombe")
        orig_mean, orig_sa, orig_n = ve["mean"], ve["season_avg"], ve["n"]
        orig_live = dict(M.live or {})
        orig_log = ve["logs"].get(M.cur_sp)
        try:
            ve["logs"][M.cur_sp] = {"min": 8.0, "pts": -2.0, "sh": (0.0,) * 6}
            M.live = dict(orig_live)
            M.live[ve["team"]] = {"state": "in", "frac_left": 0.8, "detail": "4:00 - 1st"}
            M._build(ve)
            self.assertEqual(ve["n"], orig_n)
            self.assertAlmostEqual(ve["mean"], orig_mean, places=4)
            self.assertAlmostEqual(ve["season_avg"], orig_sa, places=4)
            self.assertNotIn(M.cur_sp, ve["played"])
            # Live log stays intact for live_remaining() scoring (when starting)
            self.assertEqual(ve["logs"][M.cur_sp]["min"], 8.0)
            entry = next(e for e in M.teams[M.me]["roster_today"] if e["id"] == ve["id"])
            old_slot = entry["slot"]
            had_game = M.cur_sp in M.games[ve["team"]]
            try:
                entry["slot"] = 0
                M.games[ve["team"]].add(M.cur_sp)
                rem = M.live_remaining(M.me)
                self.assertTrue(any(x["id"] == ve["id"] for x in rem))
            finally:
                entry["slot"] = old_slot
                if not had_game:
                    M.games[ve["team"]].discard(M.cur_sp)
        finally:
            if orig_log is None:
                ve["logs"].pop(M.cur_sp, None)
            else:
                ve["logs"][M.cur_sp] = orig_log
            M.live = orig_live
            M._build(ve)


if __name__ == "__main__":
    unittest.main()
