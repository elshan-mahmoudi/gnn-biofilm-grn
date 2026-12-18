import pandas as pd

xlsx = "data/GSE123544_ProcessedDataMatrix_clinical_isolates.xlsx"
df = pd.read_excel(xlsx, sheet_name="rpg_rpg")
print("has_locus_col:", "locus" in df.columns, "| index_name:", df.index.name)
print("shape:", df.shape, "| first cols:", list(df.columns[:5]))

if df.index.name == "locus":
    df = df.reset_index()

assert "locus" in df.columns, "not found 'locus'!"


genes = df["locus"].astype(str).tolist()
with open("data/genes.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(genes) + "\n")


X = df.drop(columns=["locus"])
X = X.apply(pd.to_numeric, errors="coerce").dropna(axis=0, how="all").dropna(axis=1, how="all")
X.to_csv("data/expression.tsv", sep="\t", header=False, index=False)
print("expression.tsv written:", X.shape)
