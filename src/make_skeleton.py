import os, argparse
import numpy as np
import pandas as pd

def load_expression(path:str) -> np.ndarray:
    df = pd.read_csv(path, sep="\t", header=None)
    if df.empty:
        raise ValueError("expression.tsv is empty!")
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    X = df.values.astype(float)
    if X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError(f" dimension is:{X.shape} and not correct ")
    print(f"loaded expression: genes={X.shape[0]} samples={X.shape[1]}")
    return X



def pearson_edges(X: np.ndarray, percentile: float = 90.0) -> pd.DataFrame:
    C = np.corrcoef(X)
    C = np.nan_to_num(C)
    np.fill_diagonal(C, 0.0)
    thr = np.percentile(np.abs(C), percentile)
    mask = np.abs(C) >= thr
    src, dst = np.where(np.triu(mask, k=1))
    w = C[src, dst]
    edges = pd.DataFrame({"src": src, "dst": dst, "weight": w})
    print(f"edges (pearson, p{percentile}): {len(edges)}")
    return edges


def construct_edges(X: np.ndarray, k: int = 5) -> pd.DataFrame:

    C = np.corrcoef(X)
    C = np.nan_to_num(C)
    np.fill_diagonal(C, 0.0)
    n = C.shape[0]
    pairs = set()
    for i in range(n):
        idx = np.argsort(-np.abs(C[i]))
        idx = idx[idx != i][:k]
        for j in idx:
            a, b = (i, j) if i < j else (j, i)
            pairs.add((a, b))
    if not pairs:
        return pd.DataFrame(columns=["src","dst","weight"])
    src, dst = zip(*sorted(pairs))

    src, dst = np.array(src), np.array(dst)
    w = C[src, dst]
    edges = pd.DataFrame({"src": src, "dst": dst, "weight": w})
    print(f"edges (construct_edges={k}): {len(edges)}")
    return edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="data/expression.tsv")
    ap.add_argument("--mode", choices=["percentile","construct_edges"], default="percentile")
    ap.add_argument("--percentile", type=float, default=90.0)
    ap.add_argument("--construct_edges", type=int, default=5)
    ap.add_argument("--outdir", default="out_skeleton")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X = load_expression(args.expr)

    if args.mode == "percentile":
        edges = pearson_edges(X, percentile=args.percentile)
    else:
        edges = construct_edges(X, k=args.construct_edges)

    out_path = os.path.join(args.outdir, "edges.csv")
    edges.to_csv(out_path, index=False)
    print(f"saved: {out_path}")

if __name__ == "__main__":
    main()
