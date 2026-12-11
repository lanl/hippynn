## The stratification procedure

Both split types use the same 80/10/10 fractions and a single seeded RNG (rng = np.random.default_rng(seed)). The difference is how indices are assigned:

```
random: one global shuffle — perm = rng.permutation(N), then test = first 10%, valid = next 10%, train = rest.
stratified: balance on the reference S1–S2 gap:
Load |GAP12| = |sE2 − sE1| straight from the pool labels (the reference/oracle gap, not A-predicted).
Bin all N geometries into 20 equal-count quantile bins by |GAP12|: edges = np.quantile(gap, linspace(0,1,21)), bin_id = np.digitize(...). So each bin holds ~5% of frames, ordered from smallest gap to largest.
Within each bin, shuffle (rng.shuffle(ib)) and split that bin 80/10/10.
Concatenate the per-bin slices → global train/valid/test.
```

The effect: because every gap bin donates the same 80/10/10 proportion, each set ends up with the same gap distribution — crucially the same share of the rare near-CI frames. Random splitting lets that apex share fluctuate; stratified pins it.

Two connected points, used in the article: this |GAP12| is the reference gap (so the split is defined on truth), and Model A and Model B share one partition per (cell, split, seed) via --reuse-masks-from — stratification is applied once, by A, and B inherits it. For enol the same procedure runs on the enol pool’s |GAP12| (median ~1.08 eV vs keto ~0.08 eV), so the bin edges are much wider — same recipe, different gap scale.
