"""deterministic checks for MixSIAPy. No fitting, prior draws or MCMC.

Run with the package's PyMC environment: python -B check_design.py --root PATH
PATH is the MixSIAPy repository (defaults to the repository root).
Use --saved PATH for the original numerical_agreement_v2 folder if available.
"""
from argparse import ArgumentParser
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
parser = ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=HERE.parent)
parser.add_argument("--saved", type=Path)
parser.add_argument("--out", type=Path, default=HERE / "outputs" / "checks")
args = parser.parse_args()
root = args.root.resolve()
data = root / "mixsiapy" / "data"
sys.path[:0] = [str(root), str(root / "benchmarks")]
from numerical_configs import CONFIGS, ORDER
import mixsiapy
from mixsiapy import load_mix_data, load_source_data, load_discr_data, build_model
from mixsiapy.model import _import_pymc

pm, pt = _import_pymc()
import pytensor
from pytensor.compile.mode import Mode

assert Path(mixsiapy.__file__).resolve().parent == root / "mixsiapy"
assert len(ORDER) == len(set(ORDER)) == len(CONFIGS) == 20
TOL = 1e-12
arrays = {}
rows = []
evidence = {}
files = set()
def get(name):
    files.add(name)
    return data / name

def ordinary(c):
    return load_mix_data(get(c["mix"]), c["iso"], c.get("factors"),
                         c.get("random"), c.get("nested"), c.get("continuous"))

def load_sources(c, m):
    return load_source_data(get(c["source"]), c.get("source_factor"),
                            c.get("conc_dep", False), c["source_type"], m)

def standard_design(m):
    # The conventional implementation indexes each level's offset and gives level
    # zero a fixed zero offset. Re-express that indexing as a matrix, without
    # calling the formula encoder or pandas.get_dummies.
    fixed, blocks, random = [], {}, {}
    for i, f in enumerate(m["FAC"], 1):
        assert (f["codes"] >= 0).all()
        indicator = np.eye(f["levels"])[f["codes"]]
        if f["re"]:
            random[f"ilr_fac{i}"] = indicator
        else:
            blocks[f"ilr_fac{i}_free"] = indicator[:, 1:]
            fixed.append(f["name"])
    if m["n_ce"]:
        blocks["ilr_cont1"] = m["CE"][0][:, None]
        fixed.extend(m["cont_effects"])
    X = np.column_stack(list(blocks.values())) if blocks else np.empty((m["N"], 0))
    return fixed, X, blocks, random

def as_formula(c, m, terms, adjust=False):
    source = get(c["mix"])
    # Preserve row order and the original CSV tokens, including float precision.
    if adjust:
        csvdata = list(csv.reader(io.StringIO(source.read_text(encoding="utf-8-sig"))))
        if "Secchi:Mixed" in terms:
            csvdata[0][csvdata[0].index("Secchi:Mixed")] = "Secchi_Mixed"
            terms = ["Secchi_Mixed" if n == "Secchi:Mixed" else n for n in terms]
        for name in ("Group", "id"):
            if name in terms:
                j = csvdata[0].index(name)
                for row in csvdata[1:]:
                    row[j] = "L%03d" % int(row[j])
    rand = [f["name"] for f in m["FAC"] if f["re"]]
    def read(f):
        return load_mix_data(f, c["iso"], rand, [True] * len(rand),
                             [False] * len(rand), composition_formula=" + ".join(terms))
    if adjust:
        with TemporaryDirectory(prefix="mixsiapy_matrix_") as scratch:
            temp_csv = Path(scratch) / "recoded.csv"
            with temp_csv.open("w",encoding="utf-8",newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(csvdata)
            return read(temp_csv)
    return read(source)

def maxdiff(a, b):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.max(np.abs(a-b), initial=0.0))

def check(a,b):
    err = maxdiff(a,b)
    assert err <= TOL, err
    return err

def graph(c,m):
    s = load_sources(c,m)
    d = load_discr_data(get(c["discr"]),m)
    return build_model(m, s, d, c["alpha_prior"], c["process_err"], c["resid_err"]), s

def predict(g, p0, coeff):
    # Explicit graph inputs: no random-number generator or sampling operation.
    names = ["p_global"] + list(coeff)
    fn = pytensor.function([g[name] for name in names], g["p_ind"],
                           mode=Mode(linker="py", optimizer=None))
    return fn(p0, *coeff.values())

def basis(k):
    # Independent sequential log contrast basis, matching the paper's orientation.
    H = np.zeros((k-1,k))
    for j in range(1,k):
        H[j-1,:j], H[j-1,j] = 1., -j
        H[j-1] /= np.linalg.norm(H[j-1])
    return H

def coefficients(n, q, offset):
    return .18*np.sin(np.arange(n*q).reshape(n,q)*.7+offset)

def fixed_probe(g, k, X, blocks, random, formula_graph=None, beta_transform=None):
    # Two deterministic nonzero parameter settings per design. Probe actual
    # PyMC p_ind, not a second multiplication of both matrices by the same beta.
    H = basis(k)
    q = k-1
    errs, cross = [], []
    for offset in (0.2, 1.7):
        p0 = 1.5 + np.sin(np.arange(k)*1.3 + offset)
        p0 /= p0.sum()
        b = coefficients(X.shape[1], q, offset)
        Z = np.log(p0) @ H.T + X @ b
        u = {}
        for i, (name, M) in enumerate(random.items()):
            # Repeatable, distinct effects even for the largest individual grouping.
            u[name] = coefficients(M.shape[1], q, offset + 2 + i)
            Z += M @ u[name]
        x = {}
        start = 0
        for name, A in blocks.items():
            piece = b[start:start+A.shape[1]]
            x[name] = piece[0] if name=="ilr_cont1" else piece
            start += A.shape[1]
        assert start == X.shape[1]
        pp = predict(g,p0,{**x, **u})
        activation = Z @ H
        expected = np.exp(activation - activation.max(axis=1, keepdims=True))
        expected /= expected.sum(axis=1, keepdims=True)
        errs.append(check(pp,expected))
        if formula_graph is not None:
            fb = b if beta_transform is None else beta_transform @ b
            pp2 = predict(formula_graph,p0,dict(ilr_beta=fb, **u))
            cross.append(check(pp,pp2))
    return max(errs), max(cross) if cross else None

def sigmas(g, keys):
    # A fixed scale can be broadcast by PyTensor rather than a TensorConstant.
    return {n:float(np.asarray(g[n].owner.inputs[-1].eval()).item()) for n in keys}

def run(name):
    c=CONFIGS[name]
    if args.saved:
        cfg = json.loads((args.saved/name/"normal/python/config.json").read_text(encoding="utf-8-sig"))
        assert cfg["unit"] == name and cfg["model"] == c
    m=ordinary(c)
    terms,X,blocks,random=standard_design(m)
    n,p = X.shape
    g, s = graph(c,m)
    k = s["n_sources"]
    arrays[name+"_standard"] = X
    for key, Z in random.items():
        arrays[name+"_"+key] = Z
    r = dict(case=name, N=n, sources=k, fixed_columns=p,
             conventional_formula=" + ".join(terms) or "-", raw="not applicable",
             tested_formula="-", adjustment="-", design_max_abs=None,
             conventional_p_error=None, between_graphs_p_error=None,
             graph_scope="baseline + random" if random else "baseline only")
    info = dict(conventional_sigma=sigmas(g, blocks), random_levels={key:A.shape[1] for key,A in random.items()})
    fg = None
    if terms:
        try:
            fm = as_formula(c,m,terms)
            raw = fm["regression"]["matrix"]
            r["raw"] = "exact" if np.array_equal(raw,X) else "different: "+str(raw.shape)
            arrays[name+"_raw"] = raw
        except ValueError as exc:
            if name != "lake" or "Columns not found" not in str(exc): raise
            r["raw"] = "parser error: "+str(exc)
        if name in ("geese","cladocera","lake"):
            assert r["raw"] != "exact"
            fm=as_formula(c,m,terms,adjust=True)
            r["adjustment"] = ("rename Secchi:Mixed to Secchi_Mixed" if name=="lake" else
                               "numeric category IDs to ordered text labels L001, L002, ...")
        reg=fm["regression"]
        r["tested_formula"]=reg["formula"]
        info["column_names"]=reg["columns"]
        F=reg["matrix"]
        arrays[name+"_formula"]=F
        np.testing.assert_array_equal(m["data_iso"],fm["data_iso"])
        r["design_max_abs"]=check(X,F)
        info["exact"]=bool(np.array_equal(X,F))
        assert len(random)==len(fm["FAC"])
        for fac, Z in zip(fm["FAC"],random.values()):
            assert fac["re"]
            np.testing.assert_array_equal(Z,np.eye(fac["levels"])[fac["codes"]])
        if name=="mantis":
            # Habitat is BOTH a source-stratification key and a predictor.
            # Do not put Habitat in FAC and the formula in the same fit.
            try:
                load_sources(c,fm)
            except ValueError as e:
                assert "not a mixture factor" in str(e)
                info["source_constraint"]=str(e)
            else:
                raise AssertionError("Check whether Habitat can now be supplied separately.")
            r["graph_scope"]="matrix only: Habitat required for stratified sources"
            info["formula_predictor_sigma"]=None
        else:
            fg,fs=graph(c,fm)
            assert not any(v.name.startswith("ilr_fac") and v.name.endswith("_free")
                           or v.name=="ilr_cont1" for v in fg.free_RVs)
            assert fs["source_names"]==s["source_names"]
            r["graph_scope"]="two p_ind graphs at fixed coefficients"
            info["formula_predictor_sigma"]=sigmas(fg, ["ilr_beta"])["ilr_beta"]
            assert info["formula_predictor_sigma"]==2.5
    else:
        assert not blocks and not p
        assert m["regression"] is None
        if name == "wolves":
            assert np.array_equal(m["FAC"][1]["lookup"][m["FAC"][1]["codes"]],
                                  m["FAC"][0]["codes"]+1)
    r["conventional_p_error"],r["between_graphs_p_error"]=fixed_probe(g,k,X,blocks,random,fg)
    rows.append(r)
    evidence[name]=info
    print(name, X.shape, r["raw"], r["design_max_abs"], r["between_graphs_p_error"], flush=True)
    if name=="alligator_08":
        # The actual interaction basis is not the same as a joint-level factor.
        a = as_formula(c,m,["sex * sclass"])
        A = a["regression"]["matrix"]
        assert A.shape == X.shape and not np.array_equal(A,X)
        T = np.rint(np.linalg.lstsq(A,X,rcond=None)[0])
        assert np.linalg.matrix_rank(T)==p and np.linalg.matrix_rank(X)==p
        info["interaction_basis_error"] = check(A @ T,X)
        ag,_ = graph(c,a)
        _,info["interaction_p_error"] = fixed_probe(g,k,X,blocks,random,ag,T)
        arrays["alligator_08_interaction"]=A
        arrays["alligator_08_transform"]=T
        info["interaction_columns"]=a["regression"]["columns"]

def crop():
    c = dict(mix="crop_water_consumer.csv",source="crop_water_sources.csv",
        discr="crop_water_discrimination.csv",iso=["delta2H","delta18O"],
        alpha_prior=1,source_type="raw",process_err=True,resid_err=True)
    form = "species * biomass + species * diversity"
    m=load_mix_data(get(c["mix"]),c["iso"],["spcomp"],[True],[False],composition_formula=form)
    raw=pd.read_csv(data/c["mix"])
    species=raw.species.to_numpy()
    species_levels = ["Barley","Bean","Linseed","OSR","Pea","Wheat"]
    assert set(species)==set(species_levels) and set(raw.diversity)=={"mixture","monoculture"}
    b=raw.biomass.to_numpy(float)
    b=(b-b.mean())/b.std(ddof=1)
    monoculture=(raw.diversity.to_numpy()=="monoculture").astype(float)
    D={"species_"+sp:(species==sp).astype(float) for sp in species_levels[1:]}
    expected={**D,"biomass":b,"diversity_monoculture":monoculture}
    for key,indicator in D.items():
        expected[key+":biomass"]=indicator*b
        expected[key+":diversity_monoculture"]=indicator*monoculture
    cols=m["regression"]["columns"]
    F=m["regression"]["matrix"]
    assert len(cols)==len(set(cols))==17 and set(cols)==set(expected)
    X=np.column_stack([expected[n] for n in cols])
    assert X.shape==(176,17)
    err=check(X,F)
    np.testing.assert_array_equal(X,F)
    assert np.linalg.matrix_rank(np.column_stack([np.ones(len(X)),X])) == 18
    assert sum(":" in n for n in cols)==10
    levels=sorted(raw.spcomp.unique())
    Z=np.column_stack([raw.spcomp.to_numpy()==s for s in levels]).astype(float)
    assert levels==m["FAC"][0]["labels"]
    g,s=graph(c,m)
    assert s["n_sources"]==3 and "ilr_cont1" not in g.named_vars
    perr,_=fixed_probe(g,3,X,{"ilr_beta":X},{"ilr_fac1":Z})
    arrays.update(crop_formula=F,crop_independent=X,crop_group=Z)
    evidence["crop"]=dict(formula=form, names=cols, shape=list(F.shape),interaction_columns=10,
        per_column_errors={key:check(F[:,i],expected[key]) for i,key in enumerate(cols)},
        max_abs=err,p_error=perr,random_levels=len(levels))
    print("Crop", F.shape, "X error",err,"p error",perr)

def main():
    for name in ORDER:
        run(name)
    crop()
    assert sum(r["fixed_columns"]>0 for r in rows)==14
    assert sum(r["raw"]=="exact" for r in rows)==11
    assert sum(r["between_graphs_p_error"] is not None for r in rows)==13
    assert sum(e.get("exact",False) for e in evidence.values())==14
    evidence["provenance"]=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,
        pymc=pm.__version__,pytensor=pytensor.__version__,atol=TOL,sampling=False,
        saved_configs_verified=len(rows) if args.saved else 0,
        sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [root/"benchmarks/numerical_configs.py",root/"mixsiapy/data.py",
                          root/"mixsiapy/model.py",*(data/n for n in sorted(files))]})
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    with (out/"checks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (out/"crop_check.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["term","type","observations","entries_different","maximum_absolute_difference"])
        for j,term in enumerate(evidence["crop"]["names"]):
            a,b=arrays["crop_independent"][:,j], arrays["crop_formula"][:,j]
            writer.writerow([term,"interaction" if ":" in term else "main",len(a),
                             np.count_nonzero(a!=b),maxdiff(a,b)])
    (out/"details.json").write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding="utf-8")
    np.savez_compressed(out/"designs.npz",**arrays)
    print("All checks completed. Alligator08:",evidence["alligator_08"])
    print("Max conventional p error:",max(r["conventional_p_error"] for r in rows))
    print("Max paired p error:",max(r["between_graphs_p_error"] or 0 for r in rows))

if __name__ == "__main__":
    main()
