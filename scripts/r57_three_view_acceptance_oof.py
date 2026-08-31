"""Strict group-OOF acceptance classifier using nine ASR/Qwen text views."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))

from scripts.r32_qwen_rescue_oof import _read_jsonl
from scripts.r50_eight_candidate_ranker_oof import BASE_SOURCES, _metrics, _sha
from xh202615.text import normalize_text


SOURCES = (*BASE_SOURCES, "qwen_hot", "qwen_nohot", "qwen_cap25")
RESCUE_SOURCES = ("r3", "primary", "tse", "sensevoice", "qwen_nohot", "medoid")
CONFIGS = (
    {"kind": "extra", "min_samples_leaf": 5, "max_features": 0.8},
    {"kind": "extra", "min_samples_leaf": 10, "max_features": 1.0},
    {"kind": "random", "min_samples_leaf": 8, "max_features": 0.8},
    {"kind": "hist", "min_samples_leaf": 15, "max_leaf_nodes": 15},
)
FALSE_ACCEPT_LIMITS = (10, 12, 14, 16, 18, 19, 20)


def _sim(left: str, right: str) -> float:
    return float(Levenshtein.normalized_similarity(normalize_text(left), normalize_text(right)))


def _proto(text: str, prototypes: tuple[str, ...]) -> tuple[float, float, float]:
    norm = normalize_text(text); scores = sorted((float(Levenshtein.normalized_similarity(norm, value)) for value in prototypes), reverse=True)
    if not scores: return 0.0, 0.0, 0.0
    first = scores[0]; second = scores[min(1, len(scores)-1)]; return first, second, first-second


def _features(texts: dict[str, str], prototypes: tuple[str, ...], audio: dict[str, object], atlas: dict[str, object]) -> list[float]:
    norms = [normalize_text(texts[source]) for source in SOURCES]; lengths = [len(text) for text in norms]
    pairwise = [_sim(norms[left], norms[right]) for left in range(len(SOURCES)) for right in range(left+1, len(SOURCES))]
    values = [
        float(np.mean(lengths)), float(np.median(lengths)), float(np.max(lengths)), float(np.min(lengths)), float(np.std(lengths)),
        float(sum(bool(text) for text in norms)), float(len(set(norms))), float(max(Counter(norms).values())),
        float(np.mean(pairwise)), float(np.max(pairwise)), float(np.min(pairwise)), float(np.std(pairwise)),
    ]
    for index, source in enumerate(SOURCES):
        similarities = [_sim(norms[index], other) for other in norms]
        pmax, psecond, pmargin = _proto(norms[index], prototypes)
        values.extend((float(lengths[index]), float(not norms[index]), float(np.mean(similarities)), float(np.max(similarities)), float(np.std(similarities)), float(sum(norms[index] == other for other in norms)), pmax, psecond, pmargin))
    values.extend(pairwise)
    values.extend((
        _sim(texts["qwen_hot"], texts["qwen_nohot"]), _sim(texts["qwen_hot"], texts["qwen_cap25"]), _sim(texts["qwen_nohot"], texts["qwen_cap25"]),
        float(len(norms[SOURCES.index("qwen_hot")]) - len(norms[SOURCES.index("qwen_nohot")])),
        float(len(norms[SOURCES.index("qwen_cap25")]) - len(norms[SOURCES.index("qwen_nohot")])),
        float(audio.get("presence_score", 0.0)), float(audio.get("enhanced_cosine", 0.0)), float(audio.get("mixture_cosine", 0.0)), float(audio.get("max_cosine", 0.0)), float(audio.get("latency_ms", 0.0))/1000.0,
        float(atlas["baseline_accepted"]), float(atlas["qwen_guard"]), float(atlas["qwen_score"]), float(atlas["qwen_threshold"]), float(atlas["qwen_score"]-atlas["qwen_threshold"]), float(atlas["qwen_normalized_length"]),
    ))
    values.extend(float(str(atlas["baseline_action"]) == source) for source in BASE_SOURCES)
    return values


def _model(config: dict[str, object], seed: int):
    if config["kind"] == "hist":
        return HistGradientBoostingClassifier(max_iter=180, min_samples_leaf=int(config["min_samples_leaf"]), max_leaf_nodes=int(config["max_leaf_nodes"]), learning_rate=0.05, l2_regularization=1.0, class_weight="balanced", random_state=seed)
    cls = ExtraTreesClassifier if config["kind"] == "extra" else RandomForestClassifier
    return cls(n_estimators=180, min_samples_leaf=int(config["min_samples_leaf"]), max_features=float(config["max_features"]), class_weight="balanced", random_state=seed, n_jobs=1)


def _threshold_for_limit(scores: np.ndarray, positive: np.ndarray, limit: int) -> float:
    negative_scores = np.sort(scores[~positive])[::-1]
    if limit <= 0: return float(np.nextafter(negative_scores[0], np.inf))
    if limit >= len(negative_scores): return float(np.nextafter(negative_scores[-1], -np.inf))
    return float((negative_scores[limit-1] + negative_scores[limit]) / 2.0)


def run(args: argparse.Namespace) -> int:
    root = Path.cwd().resolve(); paths = [value for value in vars(args).values() if isinstance(value, Path)]
    if any(not path.resolve().is_relative_to(root) for path in paths): raise ValueError("all R57 paths must remain inside the current project")
    if args.output.exists() or args.decisions_output.exists(): raise FileExistsError("R57 never overwrites artifacts")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig")); rows = sorted(_read_jsonl(args.atlas_rows), key=lambda item:(len(str(item["id"])),str(item["id"])))
    canonical = {str(item["id"]):item for item in _read_jsonl(args.canonical_input_jsonl)}; r52 = {str(item["id"]):item for item in _read_jsonl(args.r52_decisions)}
    decodes = {name:{str(item["id"]):str(item.get("text","")) for item in _read_jsonl(path)} for name,path in (("qwen_hot",args.qwen_hot),("qwen_nohot",args.qwen_nohot),("qwen_cap25",args.qwen_cap25))}
    ids = {str(row["id"]) for row in rows}
    if ids != set(labels) or ids != set(r52) or any(ids != set(values) for values in decodes.values()): raise ValueError("R57 inputs must exactly cover combined development IDs")
    texts_by_id = {}; audio_by_id = {}; groups=[]; folds=[]
    for row in rows:
        sample_id=str(row["id"]); item=canonical[sample_id]; texts={source:str(item[f"{source}_text"]) for source in BASE_SOURCES}; texts.update({name:values[sample_id] for name,values in decodes.items()}); texts_by_id[sample_id]=texts; audio_by_id[sample_id]=dict(item.get("audio_features",{})); groups.append(str(row["group"])); folds.append(int(row["fold"]))
    positive=np.asarray([labels[str(row["id"])] is not None for row in rows],dtype=np.bool_); predictions=[np.full(len(rows),np.nan) for _ in CONFIGS]
    for held_fold in range(5):
        train=[i for i in range(len(rows)) if folds[i]!=held_fold]; held=[i for i in range(len(rows)) if folds[i]==held_fold]
        pool=[(normalize_text(str(labels[str(rows[i]["id"])])),groups[i]) for i in train if positive[i]]
        matrices=[]
        for indexes in (train,held):
            values=[]
            for i in indexes:
                prototypes=tuple(sorted({text for text,group in pool if group!=groups[i] and text})); values.append(_features(texts_by_id[str(rows[i]["id"])],prototypes,audio_by_id[str(rows[i]["id"])],rows[i]))
            matrices.append(np.asarray(values,dtype=np.float32))
        counts=Counter(groups[i] for i in train); weights=np.asarray([1.0/counts[groups[i]] for i in train],dtype=np.float32)
        for ci,config in enumerate(CONFIGS):
            model=_model(config,20260905+100*ci+held_fold); model.fit(matrices[0],positive[train].astype(np.int8),sample_weight=weights); predictions[ci][held]=model.predict_proba(matrices[1])[:,list(model.classes_).index(1)]
    if any(not np.isfinite(scores).all() for scores in predictions): raise ValueError("R57 OOF predictions incomplete")
    rescue_texts={source:[] for source in RESCUE_SOURCES}
    for row in rows:
        texts=texts_by_id[str(row["id"])]
        for source in RESCUE_SOURCES:
            if source=="medoid": chosen=max(SOURCES,key=lambda left:sum(_sim(texts[left],texts[right]) for right in SOURCES)); rescue_texts[source].append(texts[chosen])
            else: rescue_texts[source].append(texts[source])
    candidates=[]; decision_cache={}
    for ci,(config,scores) in enumerate(zip(CONFIGS,predictions)):
        for limit in FALSE_ACCEPT_LIMITS:
            threshold=_threshold_for_limit(scores,positive,limit); accepted=scores>threshold
            for source in RESCUE_SOURCES:
                final_texts=[]
                for i,row in enumerate(rows):
                    if not accepted[i]: final_texts.append("")
                    elif bool(r52[str(row["id"])]["accepted"]): final_texts.append(str(r52[str(row["id"])]["selected_text"]))
                    else: final_texts.append(rescue_texts[source][i])
                metric=_metrics(rows,labels,accepted.tolist(),final_texts); report={**metric,"config_index":ci,"config":config,"false_accept_limit":limit,"threshold":threshold,"rescue_source":source,"accepted":int(accepted.sum()),"positive_accepted":int((accepted&positive).sum()),"positive_rejected":int((~accepted&positive).sum())}; candidates.append(report); decision_cache[(ci,limit,source)]=(accepted,final_texts)
    eligible=[item for item in candidates if item["rr"]>=0.94]; selected=max(eligible,key=lambda item:(item["overall"],-item["false_accepts"],-item["positive_rejected"])); accepted,final_texts=decision_cache[(int(selected["config_index"]),int(selected["false_accept_limit"]),str(selected["rescue_source"]))]
    decisions=[]
    for i,row in enumerate(rows): decisions.append({"id":str(row["id"]),"fold":folds[i],"group":groups[i],"positive":bool(positive[i]),"accepted":bool(accepted[i]),"text":final_texts[i],"score":float(predictions[int(selected["config_index"])][i]),"was_accepted":bool(r52[str(row["id"])]["accepted"])})
    payload={"artifact_kind":"r57_three_view_acceptance_oof","schema_version":"v1","decision":"PROCEED" if selected["overall"]>0.8276757937271677 else "REJECT","rr_floor":0.94,"selected":selected,"candidates":candidates,"configs":CONFIGS,"sources":SOURCES,"provenance":{"labels_sha256":_sha(args.labels),"atlas_rows_sha256":_sha(args.atlas_rows),"r52_decisions_sha256":_sha(args.r52_decisions),"qwen_cap25_sha256":_sha(args.qwen_cap25)}}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.decisions_output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8",newline="\n"); args.decisions_output.write_text("".join(json.dumps(item,ensure_ascii=False,sort_keys=True)+"\n" for item in decisions),encoding="utf-8",newline="\n"); print(json.dumps({"decision":payload["decision"],"selected":selected},ensure_ascii=False)); return 0


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--labels",type=Path,required=True); p.add_argument("--canonical-input-jsonl",type=Path,required=True); p.add_argument("--qwen-hot",type=Path,required=True); p.add_argument("--qwen-nohot",type=Path,required=True); p.add_argument("--qwen-cap25",type=Path,required=True); p.add_argument("--atlas-rows",type=Path,required=True); p.add_argument("--r52-decisions",type=Path,required=True); p.add_argument("--output",type=Path,required=True); p.add_argument("--decisions-output",type=Path,required=True); return p.parse_args(argv)


if __name__=="__main__": raise SystemExit(run(parse_args()))
