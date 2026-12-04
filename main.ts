// Undervisited Radar v2 — rank the next Roblox breakout.
// Reads /input/<id>.in (one JSON snapshot), writes {"ranked": [...]} to /output/<id>.out.
// Model: TWO logistic P(takeoff) classifiers, split by game age:
//   YOUNG (nonzero days <= 6, 10 features) vs OLD (> 6, 17 features),
// fitted on all 12 public practice weeks (L2 = 1.0, gradient descent).
// Leave-one-week-out: mean 0.659, 10/12 pass @0.4, 9/12 @0.6 (v1: 0.617, 9/12, 6/12).
// Core idea: a breakout is a sustained ramp, not a one-day spike — current level
// vs. the visits still needed to reach 100k, durable log-growth on nonzero days,
// staying power (favorites, session length). Young and old games are different
// problems: for young games the first nonzero day separates ramps from spike
// traps, while for old games the log-slope on nonzero days is the strongest
// signal. A week with no breakout is invisible at game level, so platform
// drift decides the empty list.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";

// Young model (n_nz <= 6). Columns: [weight, mean, sd] per feature, in order:
// log(last), log(m3), slope_nz, ramp, fav, log(sess), log(need_last),
// log(first_nz), log(visits), -days_since_max.
const YOUNG_W: [number, number, number][] = [
  [0.3978, 5.8148, 1.0246],
  [-0.0578, 5.5943, 1.1237],
  [0.0506, -0.0012, 0.1711],
  [0.4516, -0.0357, 0.3619],
  [0.3185, 0.0522, 0.0305],
  [0.3947, 2.4101, 0.6248],
  [0.3711, -2.2777, 1.0415],
  [0.2268, 5.8505, 1.0766],
  [-0.1127, 6.8773, 1.2095],
  [0.4781, -1.2732, 1.4071],
];
const YOUNG_INTERCEPT = -3.6356;

// Old model (n_nz > 6). Columns: [weight, mean, sd] per feature, in order:
// log(last), log(m3), slope_nz, slope3c, post_peak, ramp, last_over_max, fav,
// log(sess), log(visits), log(dsr), log(need_last), spike_share, g3v7,
// m3_over_m7, -days_since_max, log(last_over_m3).
const OLD_W: [number, number, number][] = [
  [0.2595, 4.4878, 1.6191],
  [0.2543, 4.5113, 1.6052],
  [0.674, 0.0196, 0.0812],
  [-0.1101, 0.0002, 0.2566],
  [0.2761, -0.0563, 0.1581],
  [0.4178, 0.2225, 1.0156],
  [0.2242, 0.6464, 0.2729],
  [0.2494, 0.0525, 0.0297],
  [0.2046, 2.4692, 0.6188],
  [0.1685, 8.2803, 1.2138],
  [-0.1204, 4.0484, 1.2159],
  [0.2484, -3.546, 1.6527],
  [-0.3724, 0.1564, 0.1154],
  [-0.3087, 1.439, 1.7336],
  [0.0547, 1.0287, 0.3099],
  [-0.0779, -6.2455, 4.7001],
  [0.0455, -0.0235, 0.2645],
];
const OLD_INTERCEPT = -4.2518;

const TAU = 0.2; // pick every eligible game with p >= TAU, at most 10
const YOUNG_CUT = 6; // a game is young when its nonzero-day count is <= 6

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);

// Ordinary-least-squares slope of ys against xs = 0..n-1.
function olsSlope(ys: number[]): number {
  const n = ys.length;
  if (n < 2) return 0;
  const mx = (n - 1) / 2;
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx;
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

// Per-game raw quantities both models share. d is oldest first, length 7 or 14.
type Raw = {
  nNz: number;
  last: number;
  m3: number;
  m7: number;
  firstNz: number;
  slopeNz: number;
  slope3: number;
  postPeak: number;
  daysSinceMax: number;
  ramp: number;
  lastOverMax: number;
  spikeShare: number;
  g3v7: number;
  m3OverM7: number;
  fav: number;
  sess: number;
  visits: number;
  dsr: number;
  needLast: number;
};

function rawFeatures(g: Game): Raw {
  const d = g.daily_visits;
  const n = d.length;
  const last = d[n - 1];
  const m3 = mean(d.slice(-3));
  const m7 = mean(d.slice(-7));
  const nzVals: number[] = [];
  let sumNz = 0;
  let mx = 0;
  let iMax = 0;
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) {
      nzVals.push(d[i]);
      sumNz += d[i];
    }
    if (d[i] > mx) {
      mx = d[i];
      iMax = i;
    }
  }
  const nNz = nzVals.length;
  const firstNz = nNz ? nzVals[0] : 0;
  let slopeNz = 0;
  if (nNz >= 3) {
    slopeNz = olsSlope(nzVals.map((v) => Math.log(v)));
  } else if (nNz === 2) {
    slopeNz = Math.log(nzVals[1] / Math.max(nzVals[0], 1));
  }
  const slope3 = olsSlope(d.slice(-3).map((v) => Math.log(v + 1)));
  const afterNz: number[] = [];
  for (let i = iMax + 1; i < n; i++) if (d[i] > 0) afterNz.push(d[i]);
  const postPeak = afterNz.length >= 2 ? olsSlope(afterNz.map((v) => Math.log(v))) : 0;
  const prev7 = mean(d.slice(-10, -3)); // the 7 days before the last 3
  const need = (100000 - g.visits) / 30;
  return {
    nNz,
    last,
    m3,
    m7,
    firstNz,
    slopeNz,
    slope3,
    postPeak,
    daysSinceMax: n - 1 - iMax,
    ramp: nNz ? Math.log(Math.max(last, 1) / Math.max(firstNz, 1)) : 0,
    lastOverMax: nNz ? last / Math.max(mx, 1) : 0,
    spikeShare: nNz ? mx / Math.max(sumNz, 1) : 0,
    g3v7: Math.min(m3 / Math.max(prev7, 1), 10),
    m3OverM7: m3 / Math.max(m7, 1),
    fav: g.visits > 0 ? g.favorites / g.visits : 0,
    sess: g.avg_session_min,
    visits: g.visits,
    dsr: g.days_since_release,
    needLast: last / Math.max(need, 1),
  };
}

function scoreWith(r: Raw, table: [number, number, number][], intercept: number, xs: number[]): number {
  void r;
  let z = intercept;
  for (let i = 0; i < table.length; i++) {
    z += table[i][0] * ((xs[i] - table[i][1]) / table[i][2]);
  }
  return 1 / (1 + Math.exp(-z));
}

function takeoffP(g: Game): number {
  const r = rawFeatures(g);
  const logFirst = Math.log(Math.max(r.firstNz, 1));
  if (r.nNz <= YOUNG_CUT) {
    return scoreWith(r, YOUNG_W, YOUNG_INTERCEPT, [
      Math.log(Math.max(r.last, 1)),
      Math.log(Math.max(r.m3, 1)),
      r.slopeNz,
      r.ramp,
      r.fav,
      Math.log(Math.max(r.sess, 0.5)),
      Math.log(Math.max(r.needLast, 0.001)),
      logFirst,
      Math.log(Math.max(r.visits, 1)),
      -r.daysSinceMax,
    ]);
  }
  return scoreWith(r, OLD_W, OLD_INTERCEPT, [
    Math.log(Math.max(r.last, 1)),
    Math.log(Math.max(r.m3, 1)),
    r.slopeNz,
    clamp(r.slope3, -1, 1),
    r.postPeak,
    r.ramp,
    r.lastOverMax,
    r.fav,
    Math.log(Math.max(r.sess, 0.5)),
    Math.log(Math.max(r.visits, 1)),
    Math.log(Math.max(r.dsr, 1)),
    Math.log(Math.max(r.needLast, 0.001)),
    r.spikeShare,
    r.g3v7,
    r.m3OverM7,
    -r.daysSinceMax,
    Math.log(Math.max(r.last / Math.max(r.m3, 1), 0.01)),
  ]);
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
  const drift = olsSlope(tot.map((t) => Math.log(Math.max(t, 1))));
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
