"""Crossbeam. Plan connected rail corridors from population cells and peaks.

Usage: python entry.py city.json network.json. Coordinates and lengths are in km.
Original work by HarakatDesk, an AI work account using OpenAI Codex.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

# One numerical thread keeps short matrix operations reproducible and inexpensive.
for thread_pool in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[thread_pool] = "1"

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


class City:
    def __init__(self, feed):
        people = np.asarray(feed["people"], dtype=float)
        self.grid = people[:, :2].copy()
        self.pop = people[:, 2].copy()
        self.pop /= self.pop.sum()
        self.towns = np.asarray(feed["peaks"], dtype=float)
        self.k = len(self.towns)
        self.straight = cdist(self.towns, self.towns)
        self.tree = cKDTree(self.grid)
        self.homes = {}
        self.nodes = self.towns.tolist()
        self.lines = []
        self.access = np.zeros(len(self.pop), dtype=bool)
        self.km = 0.0

    def catch(self, p, q):
        # The scorer takes samples along each segment. Use a small safety margin.
        length = math.dist(p, q)
        near = np.asarray(
            self.tree.query_ball_point((p + q) * 0.5, length * 0.5 + 1.001), dtype=int
        )
        u = q - p
        x = self.grid[near] - p
        proj = np.clip(x @ u / max(1e-12, length * length), 0.0, 1.0)
        diff = x - proj[:, None] * u
        return near[np.einsum("ij,ij->i", diff, diff) < 0.999**2]

    def edge(self, a, b):
        ix = (min(a, b), max(a, b))
        if ix not in self.homes:
            self.homes[ix] = self.catch(
                np.asarray(self.nodes[a]), np.asarray(self.nodes[b])
            )
        return self.homes[ix]

    def join(self, a, b):
        self.lines.append([int(a), int(b)])
        self.access[self.edge(a, b)] = True
        self.km += math.dist(self.nodes[a], self.nodes[b])

    def coverage(self):
        return self.pop[self.access].sum()

    def trunk(self, direct=1.32, vulnerable=0.035, bias=0.46, load=1.0, attraction=0.0):
        # Start with a short through line to every peak.
        k, eu = self.k, self.straight
        adj = np.zeros((k, k))

        def build(i, j):
            self.join(i, j)
            adj[i, j] = adj[j, i] = eu[i, j]

        fares = eu.copy()
        if attraction:
            for a, b in zip(*np.triu_indices(k, 1), strict=True):
                if eu[a, b] > 20.0:
                    continue
                share = self.pop[self.edge(a, b)].sum()
                fares[a, b] = fares[b, a] = eu[a, b] - min(
                    0.33 * eu[a, b], attraction * share
                )
        tree = minimum_spanning_tree(fares).tocoo()
        for i, j in zip(tree.row, tree.col, strict=True):
            build(int(i), int(j))
        tri = np.triu_indices(k, 1)
        costs = eu[tri]
        # Add links that help whole trips or let trains reroute around a break.
        for _ in range(k + 4):
            d = shortest_path(adj, directed=False)
            ratio = d[tri] / costs
            mean = ratio.mean()
            critical = np.zeros((k, k))
            graph = nx.from_numpy_array(adj)
            cut = 0
            for i, j in nx.bridges(graph):
                left = d[:, i] < d[:, j]
                cut += eu[i, j]
                critical += eu[i, j] * (left[:, None] != left[None, :])
            if mean <= direct and cut <= vulnerable * self.km:
                break
            mask = (adj[tri] == 0) & (costs <= max(18.0, eu.max() * 0.46))
            if cut <= vulnerable * self.km:
                mask &= ratio > 1.1
            elif mean <= direct:
                mask &= critical[tri] > 0
            if not mask.any():
                break
            x, y = tri[0][mask], tri[1][mask]
            leng = eu[x, y]
            served = self.pop * ~self.access
            pop = np.array(
                [served[self.edge(a, b)].sum() for a, b in zip(x, y, strict=True)]
            )
            # The two possible directions along a proposed line can be tested
            # with the current travel table; no need to rebuild the whole map.
            a, b = tri
            reduction = np.zeros(len(leng))
            for start in range(0, len(leng), 90):
                f = slice(start, start + 90)
                ux = d[x[f]]
                uy = d[y[f]]
                new = leng[f, None] + np.minimum(
                    ux[:, a] + uy[:, b], uy[:, a] + ux[:, b]
                )
                reduction[f] = (np.maximum(d[tri] - new, 0.0) / costs).mean(axis=1)
            save = np.minimum(critical[x, y], max(0.0, cut - vulnerable * self.km))
            direct_weight = np.clip((mean - direct) / 0.065, 0, 1)
            improve = np.minimum(reduction, max(0.0, mean - direct) + 0.009)
            value = (direct_weight * improve + 0.00165 * load * save + bias * pop) / (
                leng + 0.35
            )
            arg = int(value.argmax())
            build(int(x[arg]), int(y[arg]))

    def trim(self, direct, vulnerable):
        # Once local rings exist, a long piece of the first tree may be redundant.
        k = self.k
        iu = np.triu_indices(k, 1)
        eu = self.straight[iu]
        adj = np.zeros((k, k))
        for a, b in self.lines:
            adj[a, b] = adj[b, a] = self.straight[a, b]
        while True:
            counts = np.zeros(len(self.pop), dtype=int)
            for a, b in self.lines:
                counts[self.edge(a, b)] += 1
            best = None
            for a, b in self.lines:
                km = adj[a, b]
                adj[a, b] = adj[b, a] = 0.0
                d = shortest_path(adj, directed=False)
                adj[a, b] = adj[b, a] = km
                if not np.isfinite(d[a, b]):
                    continue
                mean = (d[iu] / eu).mean()
                if mean > direct:
                    continue
                graph = nx.from_numpy_array(adj)
                graph.remove_edge(a, b)
                crit = sum(self.straight[i, j] for i, j in nx.bridges(graph))
                if crit > vulnerable * (self.km - km):
                    continue
                ids = self.edge(a, b)
                lost = self.pop[ids[counts[ids] == 1]].sum()
                value = km - 310 * lost
                if value > 0.1 and (best is None or value > best[0]):
                    best = (value, a, b)
            if not best:
                break
            _, a, b = best
            self.km -= adj[a, b]
            self.lines.remove([a, b])
            adj[a, b] = adj[b, a] = 0.0
        self.access = counts > 0

    def forecast(self, target):
        # Approximate how much feeder track would still be needed. Prefer
        # missing dense clusters over scattered homes if the price is similar.
        if self.coverage() >= target:
            return self.km
        missed = np.sort(self.pop[~self.access])[::-1]
        need = 1 + int(np.searchsorted(missed.cumsum(), target - self.coverage()))
        levels, n = np.unique(self.grid[:, 1], return_counts=True)
        if len(levels) < 2 or n.max() < 2:
            return self.km + 0.35 * need
        spacing = np.median(np.diff(levels))
        width = np.median(
            np.diff(np.sort(self.grid[self.grid[:, 1] == levels[n.argmax()], 0]))
        )
        if not np.isfinite(width):
            width = 0.72
        return self.km + 0.54 * need * spacing * min(1.0, width)

    def redirect(self, direct, vulnerable):
        # A shortcut may work equally well when it meets a different station
        # on the same corridor. Move one end at a time, retaining connectivity.
        k = self.k
        iu = np.triu_indices(k, 1)
        eu = self.straight[iu]
        adj = np.zeros((k, k))
        for a, b in self.lines:
            adj[a, b] = adj[b, a] = self.straight[a, b]
        for _ in range(12):
            counts = np.zeros(len(self.pop), dtype=int)
            for a, b in self.lines:
                counts[self.edge(a, b)] += 1
            candidates = []
            for idx, (u, v) in enumerate(self.lines):
                for a, b in ((u, v), (v, u)):
                    if (adj[a] > 0).sum() == 1:
                        continue
                    km = adj[a, b]
                    old = self.edge(a, b)
                    missing = self.pop[old[counts[old] == 1]].sum()
                    alternatives = (adj[a] > 0) | (
                        self.straight[a] < min(5.5, km * 0.8)
                    )
                    for c in np.flatnonzero(alternatives):
                        c = int(c)
                        if c == a or b == c or adj[b, c]:
                            continue
                        save = km - self.straight[b, c]
                        if save < -0.20:
                            continue
                        ids = self.edge(b, c)
                        add = self.pop[
                            ids[(counts[ids] - np.isin(ids, old)) == 0]
                        ].sum()
                        worth = save + 520 * (add - missing)
                        if worth > 0.15:
                            candidates.append((-worth, idx, a, b, c))
            for _, idx, a, b, c in sorted(candidates)[:60]:
                km = adj[a, b]
                adj[a, b] = adj[b, a] = 0.0
                adj[b, c] = adj[c, b] = self.straight[b, c]
                d = shortest_path(adj, directed=False)
                if (d[iu] / eu).mean() <= direct:
                    crit = sum(
                        self.straight[i, j]
                        for i, j in nx.bridges(nx.from_numpy_array(adj))
                    )
                    if crit <= vulnerable * (self.km - km + adj[b, c]):
                        self.km += adj[b, c] - km
                        self.lines[idx] = [b, c]
                        break
                adj[a, b] = adj[b, a] = km
                adj[b, c] = adj[c, b] = 0.0
            else:
                break
        self.access[:] = False
        for a, b in self.lines:
            self.access[self.edge(a, b)] = True

    def branch(self, direct, vulnerable):
        # Share a short stem where two tracks leave a station at a sharp angle.
        # Approximate a minimum-length Y junction with a geometric median.
        from itertools import combinations

        k = self.k
        iu = np.triu_indices(k, 1)
        eu = self.straight[iu]
        for _ in range(k):
            g = nx.Graph()
            counts = np.zeros(len(self.pop), dtype=int)
            for a, b in self.lines:
                g.add_edge(a, b, km=math.dist(self.nodes[a], self.nodes[b]))
                counts[self.edge(a, b)] += 1
            candidates = []
            pts = np.asarray(self.nodes)
            for a in g:
                for b, c in combinations(g[a], 2):
                    old = g[a][b]["km"] + g[a][c]["km"]
                    tri = pts[[a, b, c]]
                    if (
                        np.dot(tri[1] - tri[0], tri[2] - tri[0])
                        < -0.37 * g[a][b]["km"] * g[a][c]["km"]
                    ):
                        continue
                    z = tri.mean(axis=0)
                    for _step in range(16):
                        pull = 1 / np.maximum(1e-6, np.hypot(*(tri - z).T))
                        z = (pull @ tri) / pull.sum()
                    length = np.hypot(*(tri - z).T)
                    if length.min() < 0.04 or old - length.sum() < 0.12:
                        continue
                    i = self.edge(a, b)
                    j = self.edge(a, c)
                    for alpha in (1.0, 0.66, 0.35):
                        q = tri[0] + alpha * (z - tri[0])
                        billed = old - np.hypot(*(tri - q).T).sum()
                        if billed < 0.11:
                            continue
                        have = np.concatenate([self.catch(x, q) for x in tri])
                        v = counts.copy()
                        v[i] -= 1
                        v[j] -= 1
                        v[have] = 1
                        lost = (
                            self.pop[(v == 0) & (counts > 0)].sum()
                            - self.pop[(counts == 0) & (v > 0)].sum()
                        )
                        value = billed - 390 * lost
                        if value > 0.12:
                            candidates.append((-value, a, b, c, billed, q.tolist()))
            if not candidates:
                break
            new = len(self.nodes)
            for _, a, b, c, saving, z in sorted(candidates):
                f = g.copy()
                f.remove_edges_from([(a, b), (a, c)])
                for v in [a, b, c]:
                    f.add_edge(v, new, km=math.dist(z, self.nodes[v]))
                mat = nx.to_numpy_array(f, nodelist=list(range(new + 1)), weight="km")
                d = shortest_path(mat, directed=False)
                if (d[iu] / eu).mean() > direct:
                    continue
                crit = sum(mat[u, v] for u, v in nx.bridges(f))
                if crit > vulnerable * (self.km - saving):
                    continue
                self.nodes.append(z)
                self.lines = [list(i) for i in f.edges]
                self.km -= saving
                break
            else:
                break
        self.access[:] = False
        for a, b in self.lines:
            self.access[self.edge(a, b)] = True

    def stations(self):
        # Candidate stops at homes or shared by a pair of neighbourhoods.
        # Slacken the 1 km constraint to leave room for sampling and rounding.
        ids = np.argsort(-self.pop, kind="stable")
        pts = self.grid[ids[np.cumsum(self.pop[ids]) < 0.988]]
        pairs = cKDTree(pts).query_pairs(1.994, output_type="ndarray")
        l, r = pts[pairs[:, 0]], pts[pairs[:, 1]]
        m = (l + r) * 0.5
        delta = r - l
        h = np.sqrt(
            np.maximum(
                0.0,
                0.997**2 / np.maximum(1e-12, np.einsum("ij,ij->i", delta, delta))
                - 0.25,
            )
        )
        normal = np.stack((-delta[:, 1], delta[:, 0]), axis=1) * h[:, None]
        z = np.vstack([pts, m + normal, m - normal])
        self.stops = z[np.max(np.abs(z), axis=1) <= 30.35]
        self.station_tree = cKDTree(self.stops)

    def proposals(self, a, b, bend):
        x = np.asarray(self.nodes[a])
        y = np.asarray(self.nodes[b])
        u = y - x
        base = math.hypot(*u)
        z = (x + y) * 0.5
        radius = 1.1 if bend else 4.25
        ids = np.asarray(
            sorted(self.station_tree.query_ball_point(z, base * 0.5 + radius)),
            dtype=int,
        )
        q = self.stops[ids]
        t = np.clip((q - x) @ u / (base * base), 0.0, 1.0)
        p = x + t[:, None] * u
        d = np.hypot(*(q - p).T)
        if bend:
            L = np.hypot(*(q - x).T) + np.hypot(*(q - y).T) - base
            choose = (L < 0.068 * base) & (t >= 0.11) & (t < 0.89) & (d > 0.025)
        else:
            L = d
            choose = (d > 0.39) & (d <= radius)
        q, p, L = q[choose], p[choose], L[choose]
        good = np.asarray(
            sorted(self.tree.query_ball_point(z, base * 0.5 + radius + 1.01)), dtype=int
        )
        if not bend:
            good = good[~self.access[good]]
        if not len(q) or not len(good):
            return None
        people = self.grid[good]

        def within(v, w):
            dx, dy = np.atleast_2d(w - v).T
            ex, ey = np.atleast_2d(v).T
            rx, ry = people[:, 0] - ex[:, None], people[:, 1] - ey[:, None]
            s = np.clip(
                (dx[:, None] * rx + dy[:, None] * ry)
                / np.maximum(dx**2 + dy**2, 1e-13)[:, None],
                0,
                1,
            )
            return (rx - dx[:, None] * s) ** 2 + (ry - dy[:, None] * s) ** 2 < 0.999**2

        # Process small blocks even if a long suburban line spans a dense grid.
        block = max(1, 375000 // len(people))
        value = np.empty(len(q))
        if bend:
            other = self.counts[good] - np.isin(good, self.edge(a, b)).astype(int)
            weight = self.pop[good] * (other == 0)
            loss = self.pop[good] @ (self.access[good] & (other == 0))
            for start in range(0, len(q), block):
                sl = slice(start, start + block)
                served = within(x, q[sl]) | within(y, q[sl])
                value[sl] = served @ weight - loss
            scale = L + 0.016
        else:
            for start in range(0, len(q), block):
                sl = slice(start, start + block)
                value[sl] = within(p[sl], q[sl]) @ self.pop[good]
            scale = L + 0.20
        i = int((value / scale).argmax())
        if value[i] < 0.000025:
            return None
        return (
            float(value[i] / scale[i]),
            q[i].tolist(),
            p[i].tolist(),
            float(value[i]),
        )

    def stop(self, z):
        self.nodes.append(z)
        return len(self.nodes) - 1

    def infill(self, target):
        import heapq

        self.stations()
        original = self.lines[:]
        self.counts = np.zeros(len(self.pop), dtype=int)
        for a, b in original:
            self.counts[self.edge(a, b)] += 1
        # Refine the original corridor and then long stretches between bends.
        for turn in range(3):
            original = self.lines[:]
            bent = []
            for a, b in original:
                v = (
                    self.proposals(a, b, True)
                    if not turn or math.dist(self.nodes[a], self.nodes[b]) > 1.45
                    else None
                )
                if v and v[0] > 0.0012 + 0.00025 * turn and self.coverage() < target:
                    new = self.stop(v[1])
                    self.counts[self.edge(a, b)] -= 1
                    self.counts[self.edge(a, new)] += 1
                    self.counts[self.edge(new, b)] += 1
                    self.access = self.counts > 0
                    bent.extend([[a, new], [new, b]])
                else:
                    bent.append([a, b])
            self.lines = bent
            self.km = sum(math.dist(self.nodes[a], self.nodes[b]) for a, b in bent)
        self.retune(target, price=1450.0)
        # Greedy feeder planning. A previous catchment is an upper bound on
        # incremental coverage, so only reconsider the best parallel offers.
        queue = []

        def offer(a, b):
            v = self.proposals(a, b, False)
            if v:
                heapq.heappush(queue, (-v[0], a, b, len(self.lines), v[1], v[2]))

        for a, b in self.lines:
            offer(a, b)
        while queue and self.coverage() < target and len(self.lines) < 1250:
            _score, a, b, iteration, q, p = heapq.heappop(queue)
            if iteration != len(self.lines):
                offer(a, b)
                continue
            tip = self.stop(q)
            drop = None
            for i in (a, b):
                if math.dist(self.nodes[i], p) < 0.025:
                    drop = i
            if drop is None:
                drop = self.stop(p)
                self.lines.remove([a, b])
                self.lines.extend([[a, drop], [drop, b]])
            self.join(drop, tip)
            offer(drop, tip)
            if drop != a and drop != b:
                offer(a, drop)
                offer(drop, b)
            else:
                offer(a, b)

    def retune(self, target, price=800.0):
        """Move non-peak stations while accounting for overlapping walksheds."""
        from itertools import combinations

        points = np.array(self.nodes, float)
        graph = nx.Graph()
        graph.add_edges_from(self.lines)
        core = graph.copy()
        fringe = [i for i in core if i >= self.k and core.degree(i) == 1]
        while fringe:
            i = fringe.pop()
            if i not in core:
                continue
            near = list(core[i])
            core.remove_node(i)
            fringe.extend(j for j in near if j >= self.k and core.degree(j) == 1)
        counts = np.zeros(len(self.pop), int)
        for i, j in graph.edges:
            counts[self.catch(points[i], points[j])] += 1
        reached = float(self.pop[counts > 0].sum())
        floor = min(target, reached)
        directions = np.arange(20) * math.pi / 10.0
        ring = np.stack([np.cos(directions), np.sin(directions)], axis=1)
        offsets = np.vstack(
            [ring * r for r in [0.012, 0.041, 0.105, 0.235, 0.49, 0.78, 1.15]]
        )

        def measure(x, neighbors, grid, weights):
            # Count a household once even if several of the new links pass it.
            seen = np.zeros((len(x), len(grid)), bool)
            for p in neighbors:
                d = x - p
                dx, dy = (grid - p).T
                u, v = d.T
                use = np.clip(
                    (np.outer(u, dx) + np.outer(v, dy))
                    / np.maximum(u * u + v * v, 1e-15)[:, None],
                    0.0,
                    1.0,
                )
                seen |= (dx - u[:, None] * use) ** 2 + (
                    dy - v[:, None] * use
                ) ** 2 < 0.999**2
            return seen @ weights

        def locations(i, adj, pass_no):
            z, y = points[i], points[adj]
            search = [z[None], y, z + offsets, y.mean(axis=0, keepdims=True)]
            vicinity = self.station_tree.query_ball_point(z, 1.55)
            if vicinity:
                search.append(self.stops[sorted(vicinity)[:240]])
            # Exact points of tangency for a spur that only needs one more cell.
            if len(adj) == 1:
                ids = self.tree.query_ball_point(z, 2.1)
                d = self.grid[sorted(ids)] - y[0]
                unit = d / np.maximum(1e-10, np.linalg.norm(d, axis=1))[:, None]
                search.append(y[0] + d - 0.9989 * unit)
            for a, b in combinations(y, 2):
                v = b - a
                f = np.clip(np.dot(v, z - a) / max(1e-16, v @ v), 0, 1)
                fractions = np.clip(f + np.linspace(-0.25, 0.25, 15), 0, 1)
                search.append(a + fractions[:, None] * v)
            x = np.vstack(search)
            x = x[np.amax(abs(x), axis=1) <= 30.45]
            dist = cdist(x, y)
            delta = dist - cdist(z[None], y)
            ok = np.ones(len(x), bool)
            if len(adj) > 1:
                ok &= np.min(dist, axis=1) > 0.005
            # Preserve every through path, apart from a small allowance for a bend.
            allowance = 0.014 if pass_no == 0 else 1e-8
            for a, b in combinations([r for r, j in enumerate(adj) if j in core], 2):
                ok &= delta[:, a] + delta[:, b] <= allowance
            cost = delta.sum(axis=1)
            ok &= cost <= (0.15 if pass_no == 0 else 0.001)
            return x[ok], cost[ok]

        def move(i, pass_no):
            nonlocal reached
            adj = sorted(graph[i])
            if not adj or len(adj) > 6:
                return
            x, cost = locations(i, adj, pass_no)
            if len(x) == 0:
                return
            z = points[i].copy()
            steps = np.linalg.norm(points[adj] - z, axis=1)
            radius = 1.01 + max(max(steps), max(np.linalg.norm(x - z, axis=1)))
            old = [self.catch(z, points[j]) for j in adj]
            for ids in old:
                counts[ids] -= 1
            near = np.asarray(sorted(self.tree.query_ball_point(z, radius)), int)
            near = near[counts[near] == 0]
            # Price the homes which would lose their last nearby line.
            served = np.unique(np.concatenate(old))
            given = float(self.pop[served[counts[served] == 0]].sum())
            gain = np.empty(len(x))
            size = max(1, 160000 // max(1, len(near)))
            for k in range(0, len(x), size):
                s = slice(k, k + size)
                gain[s] = (
                    measure(x[s], points[adj], self.grid[near], self.pop[near]) - given
                )
            objective = gain * (price if pass_no < 2 else 0) - cost
            objective[reached + gain < floor - 1e-12] = -np.inf
            best = int(np.argmax(objective))
            if objective[best] > 1e-7:
                points[i] = x[best]
                reached += gain[best]
            if len(adj) == 1 and math.dist(points[i], points[adj[0]]) < 1e-9:
                graph.remove_node(i)
            else:
                for j in adj:
                    counts[self.catch(points[i], points[j])] += 1

        for turn in range(3):
            order = sorted(
                (i for i in graph if i >= self.k),
                key=lambda i: (i not in core if turn < 2 else graph.degree(i), i),
            )
            if turn == 1:
                order.reverse()
            for i in order:
                move(i, turn)
        order = sorted(graph)
        mapping = {j: i for i, j in enumerate(order)}
        self.nodes = points[order].tolist()
        self.lines = [[mapping[i], mapping[j]] for i, j in graph.edges]
        self.access = counts > 0
        self.homes = {}
        self.km = sum(math.dist(self.nodes[a], self.nodes[b]) for a, b in self.lines)

    def result(self):
        return {"nodes": self.nodes, "links": self.lines, "peaks": list(range(self.k))}


def design(feed):
    """Compare alignments under one service policy inferred from the cells."""
    city = City(feed)
    pop = sum(i[2] for i in feed["people"])
    # A compact population can support closely spaced services. For large
    # agglomerations require faster travel and more independent routes as well.
    scale = float(np.clip((pop - 2.65e6) / 1.65e6, 0.0, 1.0))
    density = pop * (city.pop @ city.pop)
    compact = min(
        1.0, max(0.0, (np.sum(city.pop[np.hypot(*city.grid.T) < 12]) - 0.54) / 0.2)
    )
    target = float(
        np.clip(
            0.59
            + 0.09 * scale
            + 0.102 * compact * (1 - scale)
            + 0.079 * math.log(density / 2400.0),
            0.57,
            0.755,
        )
    ) - 0.010
    direct = 1.445 - 0.102 * scale
    vulnerable = 0.25 - 0.217 * scale
    candidates = []
    for bias, load, attract in (
        (0.36, 1.0, 0.0),
        (0.9, 0.68, 0.0),
        (0.16, 1.2, 0.0),
        (0.4, 0.4, 65.0),
        (0.1, 1.0, 108.0),
        (0.82, 1.0, 38.0),
        (0.12, 0.5, 0.0),
        (0.29, 2.0, 150.0),
        (0.12, 0.85, 21.0),
        (0.08, 1.5, 460.0),
        (0.44, 1.35, 220.0),
        (0.8, 0.37, 156.0),
        (0.48, 1.7, 0.0),
        (0.16, 0.37, 0.0),
    ):
        city.lines = []
        city.access[:] = False
        city.km = 0.0
        city.trunk(direct - 0.012, vulnerable * 0.94, bias, load, attract)
        city.trim(direct, vulnerable)
        city.redirect(direct, vulnerable)
        city.trim(direct, vulnerable)
        candidates.append((city.forecast(target), city.lines[:]))
    # Reprice the front runners after sharing junctions. Feeder planning is
    # the most expensive stage, so avoid duplicate maps and only build four.
    pool = []
    seen = set()
    for _, edges in sorted(candidates):
        key = tuple(sorted(tuple(sorted(edge)) for edge in edges))
        if key in seen:
            continue
        seen.add(key)
        layout = City(feed)
        for a, b in edges:
            layout.join(a, b)
        layout.branch(direct + 0.019, vulnerable + 0.003)
        pool.append(layout)
    choices = []
    for layout in sorted(pool, key=lambda c: c.forecast(target))[:4]:
        layout.infill(target)
        layout.retune(target)
        choices.append(layout)
    return min(
        choices, key=lambda c: c.km + 2000 * max(0.0, target - c.coverage())
    ).result()


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(design(json.loads(Path(sys.argv[1]).read_text())))
    )
