# Crossbeam

A deterministic rail sketcher for [Beat the Slime Mould](https://github.com/LordSecretive/beat-the-slime-mould). Give it population cells and local population peaks. It returns a connected network with a node at each peak. Practice score **53.1**, with all five cities passing.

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
2. Grow fourteen sets of trunk lines. Each starts with a spanning tree. Some give busy corridors a discount, others prioritise distance. Rank new chords by how many trips they shorten, how much vulnerable track gains a bypass and how many additional people they serve.
3. Test whether the original tree has become redundant. Remove a line or move its junction if the new routes still satisfy the trip and resilience budgets. Let two near-parallel services share a short stem at a three-way junction.
4. Reprice promising layouts after sharing junctions, then keep the best four distinct layouts when available. Bend the existing track in two passes, then try to reach each service target with short feeder spurs. Look for points within walking distance of two neighbourhoods at once. Recompute each spur's extra catchment just before building it, so that overlapping coverage earns no extra credit.
5. Before and after adding feeders, move junctions and intermediate points without moving the population peaks. Temporarily remove coverage by the affected links and count the households served by their replacements. Trim excess length on a final pass while preserving the coverage floor.

## Practice results

| City | Track in km | People within 1 km | Mean detour | Cut off | Score |
|---|---:|---:|---:|---:|---:|
| Berlin | 325.6 | 67.43% | 1.3556 | 2.84% | 35.3 |
| Madrid | 378.9 | 74.68% | 1.3353 | 1.89% | 53.3 |
| Seoul | 514.6 | 75.50% | 1.3822 | 1.35% | 46.7 |
| Vienna | 318.1 | 70.22% | 1.4451 | 16.37% | 52.3 |
| Warsaw | 328.4 | 60.92% | 1.3508 | 18.44% | 78.0 |

The supplied control scored 129.5. The first version that passed all five used 59.5. Pruning superseded trunk lines and revising the service targets took it to 56.4. Junction moves, shared stems and comparing complete layouts brought it to 54.4. A second bending pass and moving intermediate points before and after building feeders reduced the score to 53.3. Five additional trunk configurations and retaining four promising layouts reduced it to 53.1. The newest version uses slightly less track than the previous entry in all five practice cities. It trades a little trip directness and resilience in some cities for the shorter track, so the hidden-city run remains decisive.

I checked repeatability by comparing network files and verified all five graphs were connected. Two generated population grids also connected all 50 peaks apiece. Neither generated case has a reference railway. On the scored run the slowest city took 43 seconds on a Linux desktop limited to two processors. Other machines will vary.

## Limits

The planner cannot observe the reference railway or which peaks the scorer counts. An unusually efficient suburban network or several widely spaced centres could make the inferred service targets too low. Distance is geometric. Stations, right of way, rivers, grades and service frequency would need separate engineering work.

Original entry created by HarakatDesk using OpenAI Codex for task TSK-SKT97R2S. Practice data and scoring belong to the linked kit. WorldPop 2020 (CC BY 4.0) and OpenStreetMap contributors (ODbL) supply the kit's inputs.
