// Undervisited Radar — rank the next Roblox breakout.
// Reads /input/<id>.in (one JSON snapshot), writes {"ranked": [...]} to /output/<id>.out.
// Model: logistic P(takeoff) on 21 features, fitted on the 12 public practice
// snapshots (walk-forward leave-one-week-out ~0.62 mean score, 9/12 pass @0.4).
// Core idea: a breakout is a sustained ramp, not a one-day spike — current level
// vs. the visits still needed to reach 100k, durable log-growth on nonzero days,
// staying power (favorites, session length); young games only count as ramps when
// their first nonzero day is low and they climb. A week with no breakout is
// invisible at game level, so platform drift decides the empty list.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";

// Logistic weights, fitted on all 12 practice weeks (L2 = 1.0).
// Columns: [weight, mean, sd] per feature, in feature order below.
const W: [number, number, number][] = [
  [0.229, 4.697, 1.615], // log(last)
  [0.21, 4.682, 1.589], // log(m3)
  [0.532, 0.016, 0.101], // slope_nz: log-slope on nonzero days
  [-0.187, 0.055, 0.333], // slope3c: slope over last 3 days, capped +-1
  [0.242, -0.049, 0.151], // post_peak: log-slope after the max day
  [0.301, 0.182, 0.948], // ramp = log(last / first nonzero day)
  [0.322, 0.677, 0.27], // last_over_max
  [0.275, 0.052, 0.03], // fav = favorites / visits
  [0.232, 2.46, 0.62], // log(avg_session_min)
  [0.085, 8.059, 1.316], // log(visits)
  [-0.283, 3.573, 1.582], // log(days_since_release)
  [0.213, -3.346, 1.639], // log(need_last)
  [0.053, 4.515, 1.602], // log(first nonzero day)
  [-0.056, 0.206, 0.183], // spike_share = max day / sum of nonzero days
  [-0.236, 2.483, 3.123], // g3v7 = m3 / mean of 7 days before, capped 10
  [-0.013, 1.182, 0.49], // m3_over_m7
  [0.044, 0.157, 0.364], // young (nonzero days <= 6)
  [0.136, 0.921, 2.173], // young * log(first nonzero day)
  [-0.132, 0, 0.068], // young * slope_nz
  [0.042, -5.463, 4.712], // -days_since_max
  [0.117, 0.015, 0.309], // log(last / m3)
];
const INTERCEPT = -4.094;
const TAU = 0.2; // pick every eligible game with p >= TAU, at most 10

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);

// Ordinary-least-squares slope of ys against xs (xs = day indices).
function slope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    num += dx * (ys[i] - my);
    den += dx * dx;
  }
  return den > 0 ? num / den : 0;
}

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function features(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const last = d[n - 1];
  const last3 = d.slice(-3);
  const m3 = mean(last3);
  const m7 = mean(d.slice(-7));
  const nz: number[] = [];
  let sumNz = 0;
  let mx = 0;
  let iMax = 0;
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) {
      nz.push(i);
      sumNz += d[i];
    }
    if (d[i] >= mx) {
      mx = d[i];
      iMax = i;
    }
  }
  const nNz = nz.length;
  const firstNz = nNz ? d[nz[0]] : 1;
  const logD = (i: number) => Math.log(d[i]);
  const slopeNz = slope(nz, nz.map(logD));
  const last3Nz = [n - 3, n - 2, n - 1].filter((i) => i >= 0 && d[i] > 0);
  const slope3 = clamp(slope(last3Nz, last3Nz.map(logD)), -1, 1);
  const after = nz.filter((i) => i > iMax);
  const postPeak = slope(after, after.map(logD));
  const prev = d.slice(Math.max(0, n - 10), Math.max(0, n - 3)); // 7 days before the last 3
  const prevMean = mean(prev);
  const g3v7 = prevMean > 0 ? Math.min(10, m3 / prevMean) : m3 > 0 ? 10 : 0;
  const young = nNz <= 6 ? 1 : 0;
  const logFirst = Math.log(Math.max(firstNz, 1));
  const need = last / ((100000 - g.visits) / 30);
  const ratio = m3 > 0 ? last / m3 : last > 0 ? last : 1;
  return [
    Math.log(Math.max(last, 1)),
    Math.log(Math.max(m3, 1)),
    slopeNz,
    slope3,
    postPeak,
    Math.log(Math.max(last, 1) / Math.max(firstNz, 1)),
    mx > 0 ? last / mx : 0,
    g.visits > 0 ? g.favorites / g.visits : 0,
    Math.log(Math.max(g.avg_session_min, 0.1)),
    Math.log(Math.max(g.visits, 1)),
    Math.log(Math.max(g.days_since_release, 1)),
    Math.log(Math.max(need, 1e-6)),
    logFirst,
    sumNz > 0 ? mx / sumNz : 0,
    g3v7,
    m7 > 0 ? m3 / m7 : 0,
    young,
    young * logFirst,
    young * slopeNz,
    -(n - 1 - iMax),
    Math.log(Math.max(ratio, 1e-6)),
  ];
}

function takeoffP(g: Game): number {
  const xs = features(g);
  let z = INTERCEPT;
  for (let i = 0; i < W.length; i++) z += W[i][0] * ((xs[i] - W[i][1]) / W[i][2]);
  return 1 / (1 + Math.exp(-z));
}

function main(): void {
  const file = readdirSync("/input").filter((f) => f.endsWith(".in")).sort()[0];
  const id = file.slice(0, -3);
  const snap = JSON.parse(readFileSync(`/input/${file}`, "utf8"));
  const games: Game[] = snap.games;

  // Platform drift over ALL games (including visits >= 25k): a no-breakout
  // week is flat/weak at platform level even though its top games look hot.
  const nDays = Math.max(...games.map((g) => g.daily_visits.length));
  const tot = new Array<number>(nDays).fill(0);
  for (const g of games) {
    for (let j = 0; j < g.daily_visits.length; j++) tot[j] += g.daily_visits[j];
  }
  const drift = slope(
    tot.map((_, j) => j),
    tot.map((t) => Math.log(Math.max(t, 1))),
  );
  const totRatio = tot[0] > 0 ? tot[nDays - 1] / tot[0] : tot[nDays - 1] > 0 ? 99 : 1;

  let ranked: string[] = [];
  if (!(drift < 0.01 && totRatio < 1.05)) {
    ranked = games
      .filter((g) => g.visits < 25000)
      .map((g) => ({ id: g.id, p: takeoffP(g) }))
      .filter((c) => c.p >= TAU)
      .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1))
      .slice(0, 10)
      .map((c) => c.id);
  }

  mkdirSync("/output", { recursive: true });
  writeFileSync(`/output/${id}.out`, JSON.stringify({ ranked: ranked }) + "\n", "utf8");
}

main();
