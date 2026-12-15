"""Download the MoleMapper material of docs/68 section 17 to a private local folder. Never to UNABIA or the repo.

Uses the credentials the account holder stored with `synapse config`; this script never prints or reads the token.
"""
import sys
from pathlib import Path

import synapseclient

OUT = Path(sys.argv[1])
N_SKIN, SEED = 1000, 20261215


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    syn = synapseclient.Synapse(cache_root_dir=str(OUT / "cache"))
    syn.login(silent=True)
    tables = {}
    for name, sid in (("zones", "syn51620449"), ("moles", "syn51602723"), ("skin", "syn51623722")):
        tables[name] = syn.tableQuery(f"SELECT * FROM {sid}").asDataFrame()
        tables[name].to_csv(OUT / f"{name}.csv", index=False)
        print(name, len(tables[name]), list(tables[name].columns), flush=True)
    col = [c for c in tables["skin"].columns if "image" in c.lower()]
    assert len(col) == 1, col
    ids = tables["skin"].dropna(subset=col).sort_values("skin_id").sample(N_SKIN, random_state=SEED).skin_id
    ids.to_csv(OUT / "skin_sample.csv", index=False)
    queries = {"zone_image": "SELECT * FROM syn51620449 WHERE zone_image IS NOT NULL",
               col[0]: "SELECT * FROM syn51623722 WHERE skin_id IN (" + ",".join(f"'{i}'" for i in ids) + ")"}
    for c, q in queries.items():
        files = syn.downloadTableColumns(syn.tableQuery(q), [c])
        (OUT / f"files_{c}.tsv").write_text("\n".join(f"{k}\t{v}" for k, v in files.items()), encoding="utf-8")
        print(c, len(files), "files", flush=True)


if __name__ == "__main__":
    main()
