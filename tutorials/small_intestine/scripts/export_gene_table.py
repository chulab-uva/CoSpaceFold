"""Write <task>/inputs/features.tsv (Ensembl gene ID, gene symbol), the gene table SpaceFold's plotting functions use to find genes by symbol. Read from the two Space
Ranger count files in <task>/inputs; both slides must list the same genes in the same order. Read-only on everything else.

    python scripts/export_gene_table.py --task <task>        (archival: features.tsv is in the tutorial data download)"""
import os, sys, argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); a = ap.parse_args()
    import scanpy as sc
    inp = os.path.join(a.task, "inputs"); out = os.path.join(inp, "features.tsv")
    if os.path.exists(out): raise FileExistsError(out)
    tabs = []
    for s in ("C1", "D1"):
        ad = sc.read_10x_h5(os.path.join(inp, f"{s}_filtered_feature_bc_matrix.h5"))
        tabs.append(pd.DataFrame(dict(id=ad.var["gene_ids"].astype(str).values, symbol=ad.var_names.astype(str).values)))
    if not tabs[0].equals(tabs[1]): raise ValueError("the two slides list different genes")
    t = tabs[0]
    if not t["id"].is_unique: raise ValueError("duplicate Ensembl IDs")
    t.to_csv(out, sep="\t", index=False)
    print(out, len(t), "genes;", int(t["symbol"].duplicated().sum()), "duplicated symbols")


if __name__ == "__main__": main()
