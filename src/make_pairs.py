import os, argparse, random
import pandas as pd
import networkx as nx


def load_name_to_idx(genes_txt):
    with open(genes_txt, "r", encoding="utf-8") as f:
        names = []
        for line in f:
            cleaned = line.strip()
            if cleaned != "":
                names.append(cleaned)
    name2idx = {name: i for i, name in enumerate(names)}
    return name2idx, names

def load_graph(edges_csv):
    df = pd.read_csv(edges_csv)
    G = nx.Graph()
    for _, r in df.iterrows():
        w = float(r["weight"]) if "weight" in r else 1.0
        G.add_edge(int(r["src"]), int(r["dst"]), weight=w)
    return G


def map_gold_to_idx(gold_csv, name2idx, aliases=None):
    gold = pd.read_csv(gold_csv)
    mapped, missing = [], set()
    for _, r in gold.iterrows():
        a_raw, b_raw = str(r["src"]).strip(), str(r["dst"]).strip()
        a_key, b_key = a_raw.lower(), b_raw.lower()

        a_can = aliases.get(a_key, a_raw) if aliases else a_raw
        b_can = aliases.get(b_key, b_raw) if aliases else b_raw

        a_can_key = a_can.strip().lower()
        b_can_key = b_can.strip().lower()

        if a_can_key in name2idx and b_can_key in name2idx:
            ia, ib = name2idx[a_can_key], name2idx[b_can_key]
            if ia != ib:
                x, y = (ia, ib) if ia < ib else (ib, ia)
                mapped.append((x, y))
        else:
            if a_can_key not in name2idx: missing.add(a_raw)
            if b_can_key not in name2idx: missing.add(b_raw)
    return mapped, sorted(missing)


def sample_negatives(G, pos_pairs, ratio=1):
    pos_set = set(pos_pairs)
    nodes = list(G.nodes())
    need = len(pos_pairs) * ratio
    neg = set()

    max_trials = need * 20 + 1000
    trials = 0
    while len(neg) < need and trials < max_trials:
        a, b = random.sample(nodes, 2)
        u, v = (a, b) if a < b else (b, a)
        if (u, v) not in pos_set and (u, v) not in neg:
            neg.add((u, v))
        trials += 1
    return list(neg)


def load_aliases(aliases_csv):
    df = pd.read_csv(aliases_csv)
    to_canonical = {}
    for _, r in df.iterrows():
        a = str(r["alias"]).strip().lower()
        c = str(r["canonical"]).strip()
        if a and c:
            to_canonical[a] = c
    return to_canonical


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", required=True, help="out_skeleton/edges.csv")
    ap.add_argument("--gold", required=True, help="data/gold_extended.csv  (src,dst)")
    ap.add_argument("--genes", required=True, help="data/genes.txt")
    ap.add_argument("--outdir", default="out_pairs")
    ap.add_argument("--neg-per-pos", type=int, default=1)
    ap.add_argument("--aliases", default=None, help="CSV with columns: alias,canonical (optional)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)


    name2idx_raw, _ = load_name_to_idx(args.genes)
    name2idx = {k.lower(): v for k, v in name2idx_raw.items()}


    G = load_graph(args.edges)


    aliases = load_aliases(args.aliases) if args.aliases else None


    pos_idx, missing = map_gold_to_idx(args.gold, name2idx, aliases=aliases)


    if missing:
        print("Missing genes in genes.txt:", len(missing))
        with open(os.path.join(args.outdir, "missing_genes.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(missing))


    pos_idx = [(u, v) for (u, v) in pos_idx if G.has_node(u) and G.has_node(v)]
    if not pos_idx:
        raise SystemExit("No positive pairs mapped to graph nodes. Check genes.txt vs expression.tsv ordering and gold names.")


    neg_idx = sample_negatives(G, pos_idx, ratio=args.neg_per_pos)


    pd.DataFrame(pos_idx, columns=["src","dst"]).to_csv(os.path.join(args.outdir, "pos_pairs.csv"), index=False)
    pd.DataFrame(neg_idx, columns=["src","dst"]).to_csv(os.path.join(args.outdir, "neg_pairs.csv"), index=False)

    print(f"pos_pairs: {len(pos_idx)}  saved to {os.path.join(args.outdir, 'pos_pairs.csv')}")
    print(f"neg_pairs: {len(neg_idx)}  saved to {os.path.join(args.outdir, 'neg_pairs.csv')}")

if __name__ == "__main__":
    main()
