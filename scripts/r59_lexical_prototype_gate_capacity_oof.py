"""Lexical stacking-capacity probe for fold-safe prototypes over R51 OOF."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))

from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from scripts.r52_prototype_candidate_ranker_oof import PROTOTYPE_BASES
from scripts.r53_prototype_gate_capacity_oof import _candidate_features, _evaluate, _nearest_with_scores
from xh202615.metrics import cer_stats
from xh202615.text import normalize_text


RAW_SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot")
CLASSIFIER_CS = (0.1, 1.0, 10.0)
RIDGE_ALPHAS = (0.3, 1.0, 3.0)
CLASSIFIER_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95)
REGRESSION_THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def _matrix(vectorizer, scaler, candidates, bases, incumbents, numeric, source_names, *, fit):
    if fit:
        vectorizer.fit([*candidates, *bases, *incumbents])
    candidate_x = vectorizer.transform(candidates).tocsr(); base_x = vectorizer.transform(bases).tocsr(); incumbent_x = vectorizer.transform(incumbents).tocsr()
    numeric_values = scaler.fit_transform(numeric) if fit else scaler.transform(numeric)
    source_one_hot = np.asarray([[float(name == source) for source in PROTOTYPE_BASES] for name in source_names], dtype=np.float64)
    return sparse.hstack((candidate_x, base_x, incumbent_x, candidate_x-base_x, candidate_x-incumbent_x, sparse.csr_matrix(numeric_values), sparse.csr_matrix(source_one_hot)), format="csr")


def run(args: argparse.Namespace) -> int:
    root=Path.cwd().resolve();paths=[v for v in vars(args).values() if isinstance(v,Path)]
    if any(not p.resolve().is_relative_to(root) for p in paths): raise ValueError("all R59 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists(): raise FileExistsError("R59 never overwrites artifacts")
    labels=json.loads(args.labels.read_text(encoding="utf-8-sig"));rows=sorted(_read_jsonl(args.atlas_rows),key=lambda x:(len(str(x["id"])),str(x["id"])))
    r51={str(x["id"]):x for x in _read_jsonl(args.r51_decisions)};canonical={str(x["id"]):x for x in _read_jsonl(args.canonical_input_jsonl)}
    hot={str(x["id"]):str(x.get("text","")) for x in _read_jsonl(args.qwen_hot)};nohot={str(x["id"]):str(x.get("text","")) for x in _read_jsonl(args.qwen_nohot)}
    ids={str(x["id"]) for x in rows}
    if ids!=set(labels) or ids!=set(r51) or ids!=set(hot) or ids!=set(nohot): raise ValueError("R59 inputs must exactly cover combined development IDs")
    raw_by_id={};audio_by_id={};incumbents=[];incumbent_sources=[];accepted_values=[];groups=[];folds=[]
    for row in rows:
        i=str(row["id"]);item=canonical[i];raw={s:str(item[f"{s}_text"]) for s in BASE_SOURCES};raw.update(qwen_hot=hot[i],qwen_nohot=nohot[i]);raw_by_id[i]=raw;audio_by_id[i]=dict(item.get("audio_features",{}));incumbents.append(str(r51[i]["selected_text"]));incumbent_sources.append(str(r51[i]["selected_source"]));accepted_values.append(bool(r51[i]["accepted"]));groups.append(str(row["group"]));folds.append(int(row["fold"]))
    accepted=np.asarray(accepted_values,dtype=np.bool_);baseline=_metrics(rows,labels,accepted_values,incumbents)
    classifier_predictions=[np.full((len(rows),len(PROTOTYPE_BASES)),np.nan) for _ in CLASSIFIER_CS];regression_predictions=[np.full((len(rows),len(PROTOTYPE_BASES)),np.nan) for _ in RIDGE_ALPHAS];held_texts=[None]*len(rows);fold_reports=[]
    for held_fold in range(5):
        train=[i for i in range(len(rows)) if folds[i]!=held_fold and accepted[i] and labels[str(rows[i]["id"])] is not None];held=[i for i in range(len(rows)) if folds[i]==held_fold]
        pool=[(normalize_text(str(labels[str(rows[i]["id"])])),groups[i]) for i in train]
        datasets=[]
        for split,indexes in (("train",train),("held",held)):
            candidates=[];bases=[];incs=[];numeric=[];names=[];gains=[]
            for i in indexes:
                prototypes=tuple(sorted({text for text,group in pool if group!=groups[i] and text}));raw=raw_by_id[str(rows[i]["id"])]
                details={s:_nearest_with_scores(raw[s],prototypes) for s in PROTOTYPE_BASES};ptexts={s:details[s][0] for s in PROTOTYPE_BASES}
                if split=="held": held_texts[i]=[ptexts[s] for s in PROTOTYPE_BASES]
                for source in PROTOTYPE_BASES:
                    text,nearest,second=details[source];candidates.append(normalize_text(text));bases.append(normalize_text(raw[source]));incs.append(normalize_text(incumbents[i]));names.append(source);numeric.append(_candidate_features(raw,incumbents[i],incumbent_sources[i],source,text,nearest,second,ptexts,audio_by_id[str(rows[i]["id"])],rows[i]));label=labels[str(rows[i]["id"])];gains.append(0.0 if label is None else float(cer_stats(str(label),incumbents[i]).errors-cer_stats(str(label),text).errors))
            datasets.append((candidates,bases,incs,np.asarray(numeric,dtype=np.float64),names,np.asarray(gains,dtype=np.float64)))
        tr,he=datasets;vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(1,4),min_df=2,max_features=16000,sublinear_tf=True);scaler=StandardScaler()
        train_x=_matrix(vectorizer,scaler,*tr[:5],fit=True);held_x=_matrix(vectorizer,scaler,*he[:5],fit=False)
        counts=Counter(groups[i] for i in train);weights=np.repeat(np.asarray([1.0/counts[groups[i]] for i in train]),len(PROTOTYPE_BASES));binary=(tr[5]>0).astype(np.int8);weighted=weights*(1.0+np.minimum(np.abs(tr[5]),10.0))
        for ci,c in enumerate(CLASSIFIER_CS):
            model=LogisticRegression(C=c,solver="liblinear",class_weight="balanced",max_iter=500,random_state=20260906+100*ci+held_fold);model.fit(train_x,binary,sample_weight=weighted);classifier_predictions[ci][held]=model.predict_proba(held_x)[:,list(model.classes_).index(1)].reshape(len(held),len(PROTOTYPE_BASES))
        for ai,alpha in enumerate(RIDGE_ALPHAS):
            model=Ridge(alpha=alpha,solver="lsqr");model.fit(train_x,np.clip(tr[5],-15,15),sample_weight=weights);regression_predictions[ai][held]=model.predict(held_x).reshape(len(held),len(PROTOTYPE_BASES))
        fold_reports.append({"fold":held_fold,"train_candidate_rows":train_x.shape[0],"held_candidate_rows":held_x.shape[0],"feature_columns":train_x.shape[1],"train_sparse_mb":float((train_x.data.nbytes+train_x.indices.nbytes+train_x.indptr.nbytes)/1_000_000)})
    if any(x is None for x in held_texts) or any(not np.isfinite(x).all() for x in (*classifier_predictions,*regression_predictions)): raise ValueError("R59 OOF incomplete")
    candidate_texts=[x for x in held_texts if x is not None];strategies=[];cache={}
    for family,params,preds,thresholds in (("classification",CLASSIFIER_CS,classifier_predictions,CLASSIFIER_THRESHOLDS),("regression",RIDGE_ALPHAS,regression_predictions,REGRESSION_THRESHOLDS)):
        for pi,(param,scores) in enumerate(zip(params,preds)):
            candidates=[]
            for threshold in thresholds:
                report,sources,texts=_evaluate(rows,labels,incumbents,accepted,candidate_texts,scores,threshold);candidates.append(report);cache[(family,pi,threshold)]=(sources,texts)
            selected=max(candidates,key=lambda x:(x["overall"],x["group_bootstrap_net_gain_p05"],-x["changed_text"]));strategies.append({"family":family,"parameter":param,"parameter_index":pi,"selected":selected,"candidates":candidates})
    best_strategy=max(strategies,key=lambda x:(x["selected"]["overall"],x["selected"]["group_bootstrap_net_gain_p05"]));best=dict(best_strategy["selected"]);sources,texts=cache[(str(best_strategy["family"]),int(best_strategy["parameter_index"]),float(best["threshold"]))]
    decisions=[]
    for i,row in enumerate(rows):
        label=labels[str(row["id"])];old=None if label is None else cer_stats(str(label),incumbents[i]).errors;new=None if label is None else cer_stats(str(label),texts[i]).errors;decisions.append({"id":str(row["id"]),"fold":folds[i],"group":groups[i],"positive":label is not None,"accepted":bool(accepted[i]),"incumbent_source":incumbent_sources[i],"selected_source":sources[i],"incumbent_text":incumbents[i],"selected_text":texts[i],"incumbent_error":old,"selected_error":new,"gain":None if label is None else int(old-new)})
    payload={"artifact_kind":"r59_lexical_prototype_gate_capacity_oof","schema_version":"v1","protocol_status":"STACKING_CAPACITY_NOT_NESTED","decision":"PROCEED_TO_NESTED_OOF" if best["overall"]>baseline["overall"] and best["group_bootstrap_net_gain_p05"]>0 else "REJECT","r51_baseline":baseline,"best_strategy":{**best_strategy,"selected":best},"strategies":strategies,"fold_reports":fold_reports,"provenance":{"labels_sha256":_sha(args.labels),"atlas_rows_sha256":_sha(args.atlas_rows),"r51_decisions_sha256":_sha(args.r51_decisions)}}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.decisions_output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8",newline="\n");args.decisions_output.write_text("".join(json.dumps(x,ensure_ascii=False,sort_keys=True)+"\n" for x in decisions),encoding="utf-8",newline="\n");print(json.dumps({"decision":payload["decision"],"baseline":baseline,"best":best,"family":best_strategy["family"],"parameter":best_strategy["parameter"],"max_sparse_mb":max(x["train_sparse_mb"] for x in fold_reports)},ensure_ascii=False));return 0


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--labels",type=Path,required=True);p.add_argument("--canonical-input-jsonl",type=Path,required=True);p.add_argument("--qwen-hot",type=Path,required=True);p.add_argument("--qwen-nohot",type=Path,required=True);p.add_argument("--atlas-rows",type=Path,required=True);p.add_argument("--r51-decisions",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--decisions-output",type=Path,required=True);return p.parse_args(argv)


if __name__=="__main__":raise SystemExit(run(parse_args()))
