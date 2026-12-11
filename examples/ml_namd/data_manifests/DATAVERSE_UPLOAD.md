# Dataverse upload manifest

What the Harvard Dataverse record must contain, and how it maps to the examples. The code lives in this
GitHub repository; the data + initial conditions live in the Dataverse record:

> Khanna, Ajay, 2026, *Replication Data for: Machine Learning for Non Adiabatic Excited State Molecular
> Dynamics*, https://doi.org/10.7910/DVN/HCL8EK, Harvard Dataverse.

Only the **base active-learning (BALF)** pools are shipped (GALF and random-split variants are out of
scope). The arrays follow the schema in `DATA_MANIFEST.md`.

---

## Proposed record layout

```
enol/balf/     19 .npy  : acn_R, acn_Z, acn_sE0..3, acn_F0..3,
                          acn_dENACR{12,13,23}, acn_GAP{12,13,23}, acn_GDV{12,13,23}
enol/ics/      enol1ps_R0.npy, enol1ps_V0.npy, enol1ps_Z.npy
keto/balf/     19 .npy  : acn_R, acn_Z, acn_sE0..3, acn_F0..3,
                          acn_dENACR{12,13,23}, acn_GAP{12,13,23}, acn_GDV{12,13,23}
keto/ics/      keto10ps_R0.npy, keto10ps_V0.npy, keto10ps_Z.npy
SHA256SUMS     checksums for every .npy
```

**Both pools are S0-S3** (`n_states = 3`, coupling pairs `12, 13, 23`).

## How a downloader places the data (matches the examples)

For each tautomer, the example expects the pool under `data/<taut>/balf/` and the ICs under `ics/`:

```
<repo>/examples/ml_namd/examples/enol/data/enol/balf/   <- enol/balf/   from the record
<repo>/examples/ml_namd/examples/enol/ics/              <- enol/ics/*.npy
<repo>/examples/ml_namd/examples/keto/data/keto/balf/   <- keto/balf/
<repo>/examples/ml_namd/examples/keto/ics/              <- keto/ics/*.npy
```

(Each example's `00_download_data.md` says the same.) The IC file prefixes are `enol1ps_` and `keto10ps_`.

## Integrity
Generate `SHA256SUMS` over every uploaded `.npy` and include it in the record.
