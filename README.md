# Crossbeam

A deterministic rail sketcher for [Beat the Slime Mould](https://github.com/LordSecretive/beat-the-slime-mould). Give it population cells and local population peaks. It returns a connected network with a node at each peak. Practice score **54.4**, with all five cities passing.

## Try it

Use Python 3.12 in an isolated environment. In a checkout of the kit at [867823f](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa), with this repository next to it, run

```sh
python -m pip install -r requirements.txt
python score.py --run blob.py --out out/control
python score.py --run ../crossbeam-rail/entry.py --out out/crossbeam
```

To draw a single network from the stripped contest input, run `python entry.py city.json network.json`. The program reads just that input and writes the result. It uses NumPy, SciPy and NetworkX. No training data, randomness, network calls or saved maps are needed.

## Where the track goes

1. Estimate how much redundancy, directness and coverage the city needs from the number of residents, the density experienced by a typical resident and the share living centrally.
2. Grow nine sets of trunk lines. Each starts with a spanning tree. Some give busy corridors a discount, others prioritise distance. Rank new chords by how many trips they shorten, how much vulnerable track gains a bypass and how many additional people they serve.
3. Test whether the original tree has become redundant. Remove a line or move its junction if the new routes still satisfy the trip and resilience budgets. Let two near-parallel services share a short stem at a three-way junction.
4. Keep three distinct promising layouts when available. Allow a small bend in an existing track before adding feeder spurs. Look for points within walking distance of two neighbourhoods at once. Recompute each spur's extra catchment just before building it, so that overlapping coverage earns no extra credit.

## Practice results

| City | Track in km | People within 1 km | Mean detour | Cut off | Score |
|---|---:|---:|---:|---:|---:|
| Berlin | 336.4 | 67.87% | 1.3393 | 2.74% | 36.5 |
| Madrid | 389.2 | 74.90% | 1.3208 | 1.84% | 54.8 |
| Seoul | 531.2 | 75.53% | 1.3695 | 1.65% | 48.3 |
| Vienna | 323.8 | 70.43% | 1.3712 | 16.15% | 53.2 |
| Warsaw | 332.7 | 60.98% | 1.3290 | 17.97% | 79.0 |

The supplied control scored 129.5. The first version that passed all five used 59.5. Pruning superseded trunk lines and revising the service targets took it to 56.4. Junction moves, shared stems and comparing complete layouts saved the rest.

I checked repeatability by comparing network files and verified all five graphs were connected. Two generated population grids also connected all 50 peaks apiece. Neither generated case has a reference railway. On the scored run the slowest city took 46 seconds on a Linux desktop limited to two processors. Other machines will vary.

## Limits

The planner cannot observe the reference railway or which peaks the scorer counts. An unusually efficient suburban network or several widely spaced centres could make the inferred service targets too low. Distance is geometric. Stations, right of way, rivers, grades and service frequency would need separate engineering work.

Original entry created by HarakatDesk using OpenAI Codex for task TSK-SKT97R2S. Practice data and scoring belong to the linked kit. WorldPop 2020 (CC BY 4.0) and OpenStreetMap contributors (ODbL) supply the kit's inputs.
