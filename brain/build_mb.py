"""Extract the mushroom-body circuit (one hemisphere) from FlyWire v783 into brain/mb_pack.npz.

PN -> KC -> MBON, MBON -> DAN feedback, DAN -> MBON, KC <-> APL. Edges with >= 5 synapses.
Run from starter-kit/:  uv run python ../brain/build_mb.py [right|left]
"""
import sys, json
import numpy as np, pandas as pd, pyarrow.feather as pf

SIDE = sys.argv[1] if len(sys.argv) > 1 else "right"
MIN_SYN = 5
D = "data/"
a = pd.read_csv(D + "Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
a = a.drop_duplicates("root_id")
s = a[a.side == SIDE]
kc = s[s.cell_class == "Kenyon_Cell"]
mbon = s[s.cell_class == "MBON"]
dan = s[s.cell_class == "DAN"]
pn = s[(s.cell_class == "ALPN") & (s.top_nt == "acetylcholine")]
apl = s[s.cell_type == "APL"]

e = pf.read_table(D + "proofread_connections_783.feather",
                  columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"]).to_pandas()
e = e.groupby(["pre_pt_root_id", "post_pt_root_id"], as_index=False).syn_count.sum()
e = e[e.syn_count >= MIN_SYN]


def mat(pre, post):
    pi = {r: i for i, r in enumerate(pre.root_id)}
    qi = {r: i for i, r in enumerate(post.root_id)}
    sub = e[e.pre_pt_root_id.isin(pi) & e.post_pt_root_id.isin(qi)]
    m = np.zeros((len(post), len(pre)), dtype=np.float32)       # rows = post, cols = pre
    m[sub.post_pt_root_id.map(qi).values, sub.pre_pt_root_id.map(pi).values] = sub.syn_count.values
    return m


W = dict(pn_kc=mat(pn, kc), kc_mbon=mat(kc, mbon), mbon_dan=mat(mbon, dan), dan_mbon=mat(dan, mbon),
         dan_kc=mat(dan, kc), kc_dan=mat(kc, dan), kc_apl=mat(kc, apl), apl_kc=mat(apl, kc),
         mbon_mbon=mat(mbon, mbon))
# drop PNs with no KC output and KCs with no PN input (visual-only / unconnected at this threshold)
keep_pn = W["pn_kc"].sum(0) > 0
nt_sign = {"acetylcholine": 1, "glutamate": -1, "gaba": -1, "dopamine": 0}
meta = dict(
    side=SIDE, min_syn=MIN_SYN,
    n=dict(pn=int(keep_pn.sum()), kc=len(kc), mbon=len(mbon), dan=len(dan), apl=len(apl)),
    synapses={k: int(v.sum()) for k, v in W.items()},
    edges={k: int((v > 0).sum()) for k, v in W.items()},
    kc_inputs_per_cell=float((W["pn_kc"] > 0).sum(1).mean()),
    kc_with_pn_input=int(((W["pn_kc"] > 0).sum(1) > 0).sum()),
)
W["pn_kc"] = W["pn_kc"][:, keep_pn]
np.savez_compressed(
    "../brain/mb_pack.npz", **W,
    kc_type=kc.cell_type.astype(str).values, mbon_type=mbon.cell_type.astype(str).values,
    mbon_sign=np.array([nt_sign.get(x, 0) for x in mbon.top_nt], dtype=np.int8),
    dan_type=dan.cell_type.astype(str).values, pn_type=pn.cell_type.astype(str).values[keep_pn],
    meta=json.dumps(meta))
print(json.dumps(meta, indent=1))
print("DAN types:", dan.cell_type.astype(str).str.extract(r"^(PAM|PPL1|PPL2|PPM)")[0].value_counts().to_dict())
print("MBON nt:", mbon.top_nt.value_counts().to_dict())
