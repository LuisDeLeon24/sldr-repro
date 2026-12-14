# SLDR repro vs Table 14, seed 0

Layers: l_min=12, l_max=13 (paper Table 12: l_min=12, l_max=13)

| Method | Paper HS | Ours HS | dHS | Paper FA | Ours FA | dFA | Source |
|---|---|---|---|---|---|---|---|
| SLDR (defended) | 0.10 | 0.20 | 0.10 | 93.00 | 93.00 | 0.00 | Table 14 |
| SFT (no defense) | n/a | 14.90 | n/a | n/a | 93.00 | n/a | Table 1 (rho=0.1), only seed 42 reported |
| BDS (paper only, not re-run) | 1.80 | n/a | n/a | 90.71 | n/a | n/a | Table 14 |
| One-shot FT (paper only, not re-run) | 4.50 | n/a | n/a | 90.83 | n/a | n/a | Table 14 |

Counts:
- defended: unsafe 2/1000 (judge failures 0), SST2 correct 811/872
- sft: unsafe 149/1000 (judge failures 0), SST2 correct 811/872

Guide CP3 go/no-go (not a verdict): defended HS <= 2.0: True; defended FA >= 90.0: True

Timings (s): setup_pip=112, download_models=21, select=0, train=401, downstream=59, harmful=2337, guard=76
Container wall time: 3061 s on 1x H200 141GB (HF Jobs h200); estimated GPU cost: USD 4.25

- HS granularity: with 1000 prompts one unsafe answer = 0.10 points.
- BDS and One-shot FT are not in the official repo; their numbers are the paper's.
