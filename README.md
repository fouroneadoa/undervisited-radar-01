[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/fouroneadoa/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/fouroneadoa/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

Entry for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout** bounty ($500 in USDC).

A program that reads one JSON snapshot of Roblox game records from `/input/<id>.in` and writes a ranked list of at most 10 game ids it expects to pass 100,000 visits within 30 days to `/output/<id>.out`.

## How it works

- **Takeoff classifier, not a projection.** A logistic regression (21 features) estimates P(takeoff) for every eligible game (`visits < 25,000`). Breakouts grow ×22–×1,311 in 30 days; one-day spikes only ×2–6, so the model rewards a *sustained ramp* and punishes spikes:
  - current level vs. what is still needed (`last`, `m3`, `need_last`),
  - durable log-growth on nonzero days (`slope_nz`, `ramp`, `last_over_max ≈ 1`, max day = yesterday),
  - staying power (`favorites/visits`, `avg_session_min`),
  - young games only count as ramps when their first nonzero day is low and they climb (`young × log(first_nz)`); a high first day that fades is a spike trap.
- **No-breakout weeks are decided by platform drift, not by game scores.** If the whole platform's log-drift is under 0.010 *and* total day-14 / day-1 is under 1.05, the answer is an empty list — a top game in such a week looks hot but never breaks out.
- Otherwise, pick every eligible game with p ≥ 0.20, likeliest first, at most 10.

Weights were fitted on the 12 public practice snapshots (walk-forward leave-one-week-out: 9/12 pass @0.4, mean score 0.617; expected final ≈ 66/100). Deterministic, no network, no randomness, runs in well under 2 s per snapshot.

## Run

```sh
node main.ts   # reads /input/<id>.in, writes /output/<id>.out
```

Requires Node.js 22+. Single file, no dependencies.
