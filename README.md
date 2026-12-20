# Fantasy Model (ESPN points league)

A small web app that runs on your Mac. It opens in your browser, but nothing leaves your computer except the requests to ESPN.

## Install (once)

1. Unzip the folder anywhere.
2. Sign in at fantasy.espn.com in Firefox.
3. macOS blocks downloaded apps. To allow this folder once, open Terminal, type `xattr -dr com.apple.quarantine ` (with a space at the end), drag the folder into the window, and press Enter.
4. Double-click **install.command**. It installs Python packages, then opens the app. The first time, the app asks for your ESPN login (one click if you're signed in with Firefox) and which team is yours.

## Use

Double-click **Fantasy Model**. You can drag it to your Dock. It opens a page with:

| Section | What it does |
|---|---|
| **Live** | Updates itself while it's open: win chance, today's moves, games in progress, days, best moves and injuries. Every 2 minutes during games, every 10 otherwise, and a full re-plan every 30 minutes or as soon as something changes (a new day, a roster move, an injury status, or your Settings). **Re-plan now** forces one. Pick another team from the menu |
| **Trade finder** | Pick a team, tick the players it would trade, and see fair offers from every other team: each side's gain in season points (playoff games count 1.5× by default), who each side must drop (or open spots) in uneven trades, extra cost for superstars (projected over 40) unless one comes back, owners' trade-block marks (likely / not likely), playoff games gained or lost, and veto risk based on how fair it looks at a glance |
| Weekly report | Pick a week (blank = this week). Add planned changes like `Jaylen Brown@12/14` or `Coby White@12/14`. Shows win chance, greedy and combination plans, every move ranked, and free agents |
| Player lookup | Projection, floor and ceiling, a chart of every game, the next 7 days, and teammate effects |
| Trade check | Rest-of-season value of each side, with a chart |
| Backtest | Replays past weeks to see which planner's moves really scored more. Also shows why predicted gains run high (failed pickups, players sitting, fewer points per game) and saves a correction for the live model |
| Projection accuracy | Compares every projection made before a game with what the player scored, tests other recency settings, and says whether to change them. Also tests minutes-based projections, replays every past morning to check the chance of playing, and measures back-to-backs and opponents; each is used only if it tested better (also part of every backtest). Takes a minute or two because it reads injury news |
| Recent results | Every report you've run |
| Injury notes & settings | Edit the keep list and injury notes |
| ESPN login | Re-read your login from Firefox. Sign out of ESPN and back in first if ESPN starts refusing |

Each report is saved as one HTML file in `output/`, named with the date and time. Every table can be sorted by clicking a column name and filtered with the box under it. Text boxes match words (start with `!` to exclude). Number boxes take `>30`, `<5`, `>=2` or a range like `20-35`. The full tables (every simulation, all moves, all free agents, all players) are download links inside each report.

The app quits by itself a few seconds after you close its last tab (it waits for any running job to finish first), after 4 hours without use, or with the **Quit app** button.

## Injury notes

The model reads injury news by itself: a return date like "targeting Thursday", "could return as soon as Friday" or "re-evaluated in 7-10 days" sets the player out until then, with that first game's chance (90% for "will return", 70% for "targeting", 55% for "could return"). A player just ruled out with no timeline counts as day to day. The Injuries table shows what each player's latest news said and how the model is treating him. A player coming off IR gets a roster spot automatically: an injured player moves to IR in his place, or your least valuable player not on the keep list is dropped.

Your own notes always win, so delete old ones once the news covers a player. To add one, put it under `"overrides"`:
- `"back": "12/21"`: won't play before this date.
- `"p": 0.8`: chance he plays each game.
- `"mult": 0.8`: scale his projection, for example for a minutes limit.
- `"until": "1/15"`: when the note stops applying.

Example: `"Myles Turner": {"back": "12/20", "p": 0.9, "until": "1/15"}`

## Command line (optional)

Everything in the app is also a command. From this folder, after `source .venv/bin/activate`:

| Command | What you get |
|---|---|
| `python fantasy_model.py report --week 9 --open` | Report for one week (no --week = this week) |
| `python fantasy_model.py plan --week 9` | Greedy and combination plans |
| `python fantasy_model.py backtest --open` | Backtest (`--all-teams` for every team) |
| `python fantasy_model.py need --day 12/10` | Margin you need on a given day |
| `python fantasy_model.py player "Pascal Siakam"` | Player numbers |
| `python fantasy_model.py trade --give "A" "B" --get "C"` | Trade value |

## How it works

- **Projection:** recent games weighted more (half-life of 8 games), blended with last season as a baseline. If it tests better, the model instead projects minutes from the last few games times points per minute (a slow 20-game average), which reacts faster to role changes. Setting: `"projection_method"`: `"auto"` (default), `"points"` or `"minutes"`.
- **SD:** game-to-game spread, also blended toward a typical value when the sample is small.
- **Chance of playing:** ESPN status plus how often he has missed games this season. Projection accuracy replays every past morning with only what was known then and checks these chances against who really played. For players with no injury status or note, the chances are then recalibrated from that history (second nights of back-to-backs, stars resting, how far ahead the game is), but only if that predicted better on weeks it hadn't seen. The result is saved and used until the next check. Setting: `"availability_calibration"`: `"auto"`, `"on"` or `"off"`.
- **Back-to-backs:** scoring on the second night of a back-to-back is measured against other nights and used only if it tests better. Setting: `"back_to_back_adjustment"`: `"auto"`, `"on"` or `"off"`.
- **Teammate effects:** for every rotation teammate (15+ minutes), the extra minutes a player gets when that teammate sits, times his points per minute. Usage is adjusted only when a star sits. Effects need 3+ games without that teammate and are shrunk toward zero, and they apply only on days the teammate is expected to miss.
- **Opponent matchups:** for every past game, the model compares what the player scored with the projection it would have made beforehand, grouped by opponent and position (guards, forwards, centers). Each team's effect is shrunk toward zero by how much of it could be chance. It's used only if, replaying the season a week at a time, it made projections clearly more accurate; the model re-checks this every run. To force it, set `"opponent_adjustment": "on"` or `"off"` in Settings (default `"auto"`). Results are in the Projection accuracy report.
- **Simulation:** each day the top 10 available players start, and points are drawn from each player's average and SD.
- **Live games:** during games, the report reads ESPN's public scoreboard. Points already scored are in the live score. For each starter in a game in progress, it adds his usual game times the share of the game left, with the spread shrunk to match, and lists those players under "Games in progress". Rerun the report during games to update the win chance.
- **Opponent's pickups:** the simulation adds the points your opponent should gain from their own future pickups this week. Each backtest measures every team's real streaming and saves it; before the first backtest, the model uses each team's pickups per week times 15 points.
- **Value above replacement:** (projection − 30) × chance he plays, per game.
- **Two planners:**
  - The greedy planner adds the single best move, then repeats.
  - The combination planner keeps the 5 best partial plans each round, tries each one's 5 best next moves, scores combinations by simulated win chance, and re-checks the winner on fresh simulations.
- **Realistic expected gains:** planners pick the moves that look best, and the best-looking moves are partly ones whose projections happen to be too high, so they deliver less than predicted. Each backtest measures real gain ÷ predicted gain (moves that would have failed left out) and saves it; the live model multiplies every move's expected gain by it, so the gains in reports are realistic and a move has to clear the 8-point bar after the correction. Inside the backtest, each week uses only earlier weeks' ratio. Setting: `"gain_calibration"`: `"auto"` or `"off"`.
- **Players with little history:** for players with no usable last season, Projection accuracy tests pulling their average toward replacement level by a few games' worth, and the model does it if that tested better. Setting: `"small_sample_shrink"`: `"auto"`, `"on"` or `"off"`.
- **Shooting luck:** hot and cold shooting stretches mostly don't last. Each past game is rescored as if he had shot his true 2-point, 3-point and free-throw percentages (this season's makes and attempts plus last season's at 75% weight, pulled toward league average), and 75% of the difference is taken out before averaging. Shot volume, minutes and everything else still count in full. Make versus miss is worth 4 points on a 2, 6 on a 3 and 2 on a free throw in this league's scoring. The All players table shows it as `shooting_luck_adj` (positive: he has shot below his norm lately, so the model adds points back). Setting: `"shooting_regression"`: 0.75 (0 turns it off, 1 removes all of it).
- **Last season and age:** last season's average (also luck-adjusted) is half of the starting point, the other half is this season's. It is scaled by the usual change for the player's age: about +10% at 21, +5% at 23, 0 at 26 to 27, -3% at 30, -6% at 33, -10% at 35+. Ages come from ESPN's public team rosters and are saved for a week. Columns: `age`, `last_season_avg`, `last_season_adj`. Setting: `"age_adjustment"`: true or false.
- **First games back from injury:** after missing 4 or more straight games, his 1st game back is projected at 90% and his 2nd at 95% (minutes limits). Setting: `"return_ramp"`: [0.90, 0.95], or [] to turn it off.
- **Role:** recent games carry the most weight (half-life 8 games), and teammate absences shift minutes and usage, so role changes show up within a few games. Scaling last season by this season's minutes was tested and made projections slightly worse, so it isn't used.
- **Testing the adjustments:** Projection accuracy compares projections with and without the shooting and age adjustments, against the next game and against the average of the next 10 games.
- **Moves per week:** `"weekly_move_limit"` is 7 per matchup week (any number on one day). Set it to another number, `null` for no limit, or `"game_days"` for one per day with games. Plans use at most what's left, up to `"max_planned_moves"` (10), and every move still has to clear the 8-point bar and its long-term cost.
- **Decided weeks:** once this week's win chance is at or above `"decided_high"` (95%) or at or below `"decided_low"` (5%), the report and the Live page plan next week instead. Moves that would start before next week's first game are suggested now, using this week's spare moves (they count toward this week's limit, so next week keeps its full 7), so you get next week's best pickups first. A drop is moved up only if this week stays on the same side of the line; otherwise it waits until after this week's last game. If the win chance moves back inside the range, the plan switches back.
- **Daily re-planning:** the weekly report opens with a "Do today" box listing only today's moves. Run it each morning; the rest of the week is re-planned with the newest injury news.
- **Backtest:** rewinds to the start of each past week and runs both planners. It scores their moves, your real moves (from your day-by-day rosters) and no moves the same way, with what players actually scored, against your opponent's real total. It reports points added per week versus no moves and versus your moves, plus points per move. Planner pickups fail if another team owned that player that day or he was still on waivers (2 days after a drop). It also replays daily re-planning: every morning the integer program re-plans with only what was known that day and makes just that day's moves.

## Known limits

- Live estimates ignore blowouts and foul trouble.
- Sudden role changes and trades are picked up slowly, because effects come from past games. Projection accuracy measures how much this costs and which recency settings work best.
- Weeks are assumed to run Monday to Sunday.
