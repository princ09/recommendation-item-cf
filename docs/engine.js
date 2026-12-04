// Item-item collaborative filtering with adjusted cosine similarity, shrinkage and a popularity fallback.
export const rng = seed => () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
export const CATALOG = (() => { // 4 taste clusters x 10 items
  const groups = { Outdoors: ['Trail shoes', 'Tent', 'Sleeping bag', 'Headlamp', 'Water filter', 'Day pack', 'Trekking poles', 'Camp stove', 'Rain shell', 'Hammock'], Kitchen: ['Chef knife', 'Cast iron pan', 'Stand mixer', 'Pour-over kit', 'Spice rack', 'Dutch oven', 'Blender', 'Cutting board', 'Kettle', 'Rice cooker'], Tech: ['Mechanical keyboard', 'USB-C hub', 'Webcam', 'Monitor arm', 'SSD drive', 'Noise-cancelling headphones', 'Smart plug', 'Router', 'Power bank', 'Desk lamp'], Books: ['Sci-fi novel', 'History of Rome', 'Cookbook', 'Poetry set', 'Comic omnibus', 'Mystery box set', 'Design handbook', 'Biography', 'Travel memoir', 'Atlas'] };
  const items = []; let id = 0; for (const [g, names] of Object.entries(groups)) for (const n of names) items.push({ id: id++, name: n, group: g }); return items;
})();
export function syntheticRatings(seed = 1, users = 300) { // users prefer 1-2 groups; ratings 1..5
  const r = rng(seed), R = []; const groups = ['Outdoors', 'Kitchen', 'Tech', 'Books'];
  for (let u = 0; u < users; u++) { const fav = [groups[u % 4]]; if (r() < 0.3) fav.push(groups[Math.floor(r() * 4)]);
    for (const it of CATALOG) { const liked = fav.includes(it.group); if (r() < (liked ? 0.5 : 0.04)) R.push({ user: u, item: it.id, rating: liked ? 4 + Math.round(r()) : 1 + Math.round(r() * 2) }); } }
  return R;
}
export class Recommender {
  constructor(ratings, { shrink = 5, minCommon = 2 } = {}) { this.shrink = shrink; this.minCommon = minCommon; this.fit(ratings); }
  fit(ratings) {
    this.byUser = new Map(); this.byItem = new Map(); this.itemMean = new Map(); this.pop = new Map();
    for (const { user, item, rating } of ratings) { (this.byUser.get(user) || this.byUser.set(user, new Map()).get(user)).set(item, rating); (this.byItem.get(item) || this.byItem.set(item, new Map()).get(item)).set(user, rating); }
    this.userMean = new Map([...this.byUser].map(([u, m]) => [u, [...m.values()].reduce((a, b) => a + b, 0) / m.size]));
    for (const [i, m] of this.byItem) { this.pop.set(i, m.size); }
    this.sim = new Map(); // item -> Map(item -> similarity)
    const items = [...this.byItem.keys()];
    for (let a = 0; a < items.length; a++) for (let b = a + 1; b < items.length; b++) {
      const A = this.byItem.get(items[a]), B = this.byItem.get(items[b]); let dot = 0, na = 0, nb = 0, common = 0;
      const [small, big] = A.size < B.size ? [A, B] : [B, A];
      for (const [u] of small) if (big.has(u)) { const mu = this.userMean.get(u); const x = A.get(u) - mu, y = B.get(u) - mu; dot += x * y; na += x * x; nb += y * y; common++; }
      if (common < this.minCommon || na === 0 || nb === 0) continue;
      const s = (dot / Math.sqrt(na * nb)) * (common / (common + this.shrink));
      (this.sim.get(items[a]) || this.sim.set(items[a], new Map()).get(items[a])).set(items[b], s);
      (this.sim.get(items[b]) || this.sim.set(items[b], new Map()).get(items[b])).set(items[a], s);
    }
  }
  similar(item, k = 5) { return [...(this.sim.get(item) || [])].sort((a, b) => b[1] - a[1]).slice(0, k).map(([id, s]) => ({ id, sim: s })); }
  // recommend for an ad-hoc profile: Map(item -> rating) so new users work without refitting
  recommend(profile, k = 8) {
    const rated = new Set(profile.keys()); const liked = [...profile].filter(([, r]) => r >= 4);
    if (liked.length === 0) return this.popular(k, rated).map(x => ({ ...x, because: null, reason: 'popular right now (no history yet)' }));
    const scores = new Map();
    for (const [i, r] of liked) for (const [j, s] of this.sim.get(i) || []) { if (rated.has(j) || s <= 0) continue; const e = scores.get(j) || { score: 0, best: null, bestSim: 0 }; e.score += s * (r - 2); if (s > e.bestSim) { e.best = i; e.bestSim = s; } scores.set(j, e); }
    const out = [...scores].sort((a, b) => b[1].score - a[1].score).slice(0, k).map(([id, e]) => ({ id, score: +e.score.toFixed(3), because: e.best, reason: 'similar to ' + CATALOG[e.best].name }));
    if (out.length < k) for (const p of this.popular(k, new Set([...rated, ...out.map(o => o.id)]))) if (out.length < k) out.push({ ...p, because: null, reason: 'popular filler' });
    return out;
  }
  popular(k, exclude = new Set()) { return [...this.pop].filter(([i]) => !exclude.has(i)).sort((a, b) => b[1] - a[1]).slice(0, k).map(([id, n]) => ({ id, score: n })); }
}
// leave-one-out evaluation: hide one liked item per user, see if it appears in top-K; compare with a popularity baseline
export function evaluate(ratings, k = 10) {
  const byUser = new Map(); ratings.forEach(r => (byUser.get(r.user) || byUser.set(r.user, []).get(r.user)).push(r));
  const r = rng(42), held = new Map(), train = [];
  for (const [u, rs] of byUser) { const likes = rs.filter(x => x.rating >= 4); if (likes.length >= 3) { const h = likes[Math.floor(r() * likes.length)]; held.set(u, h.item); train.push(...rs.filter(x => x !== h)); } else train.push(...rs); }
  const model = new Recommender(train); let hitCF = 0, hitPop = 0, n = 0;
  for (const [u, item] of held) { const prof = new Map(train.filter(x => x.user === u).map(x => [x.item, x.rating])); n++;
    if (model.recommend(prof, k).some(x => x.id === item)) hitCF++; if (model.popular(k, new Set(prof.keys())).some(x => x.id === item)) hitPop++; }
  return { users: n, hitRateCF: hitCF / n, hitRatePopularity: hitPop / n, k };
}
