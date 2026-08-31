"""Low-resource FireRedASR2 CTC probe against the current nine-candidate oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))

from scripts.r31_qwen3_onnx_probe import _existing_rows, _load_audio, _read_jsonl, _selection_ids
from xh202615.data import load_dataset
from xh202615.metrics import cer_stats


BASE_SOURCES = ("r3", "primary", "energy", "tse", "sensevoice", "whisper")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(path: Path) -> Path:
    result=path.resolve()
    if not result.is_relative_to(Path.cwd().resolve()): raise ValueError(f"R61 path must remain inside the current project: {path}")
    return result


def _resolve(model_dir: Path) -> tuple[Path,Path]:
    root=_inside(model_dir)
    models=sorted(path.resolve() for path in root.rglob("model.int8.onnx") if path.is_file());tokens=sorted(path.resolve() for path in root.rglob("tokens.txt") if path.is_file())
    if len(models)!=1 or len(tokens)!=1: raise FileNotFoundError(f"expected one model.int8.onnx and one tokens.txt under {root}; found {len(models)} and {len(tokens)}")
    return models[0],tokens[0]


def decode(args: argparse.Namespace) -> int:
    for value in vars(args).values():
        if isinstance(value,Path): _inside(value)
    if not 1<=args.num_threads<=2: raise ValueError("num_threads must be 1 or 2")
    selection=json.loads(args.selection.read_text(encoding="utf-8"));ids=_selection_ids(selection);requested=set(ids);samples={str(x.id):x for x in load_dataset(args.dataset_root,("pos","neg"))}
    if requested-set(samples): raise ValueError("R61 selected IDs are missing from the dataset")
    completed=_existing_rows(args.output,requested);model,tokens=_resolve(args.model_dir)
    import sherpa_onnx
    recognizer=sherpa_onnx.OfflineRecognizer.from_fire_red_asr_ctc(model=str(model),tokens=str(tokens),num_threads=args.num_threads,decoding_method="greedy_search",debug=False,provider="cpu")
    args.output.parent.mkdir(parents=True,exist_ok=True);recipe={"family":"fire_red_asr2_ctc_zh_en_int8","model_sha256":_sha(model),"tokens_sha256":_sha(tokens),"num_threads":args.num_threads}
    with args.output.open("a",encoding="utf-8",newline="\n") as handle:
        for position,sample_id in enumerate(ids,start=1):
            if sample_id in completed: continue
            sample=samples[sample_id];signal=_load_audio(sample.command_audio);started=time.perf_counter();stream=recognizer.create_stream();stream.accept_waveform(16000,signal);recognizer.decode_stream(stream);latency=(time.perf_counter()-started)*1000;row={"id":sample_id,"text":str(stream.result.text),"latency_ms":latency,"audio_sha256":_sha(sample.command_audio),"recipe":recipe};handle.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n");handle.flush();print(json.dumps({"completed":position,"total":len(ids),"id":sample_id,"latency_ms":round(latency,1)},ensure_ascii=False),flush=True)
    return 0


def evaluate(args: argparse.Namespace) -> int:
    for value in vars(args).values():
        if isinstance(value,Path): _inside(value)
    if args.output.exists(): raise FileExistsError(args.output)
    selection=json.loads(args.selection.read_text(encoding="utf-8"));hard_ids={str(x) for x in selection["hard_ids"]};ids=set(_selection_ids(selection));labels=json.loads(args.labels.read_text(encoding="utf-8-sig"));canonical={str(x["id"]):x for x in _read_jsonl(args.canonical_input_jsonl)};decoded={str(x["id"]):str(x.get("text","")) for x in _read_jsonl(args.decode_output)};views={name:{str(x["id"]):str(x.get("text","")) for x in _read_jsonl(path)} for name,path in (("qwen_hot",args.qwen_hot),("qwen_nohot",args.qwen_nohot),("qwen_cap25",args.qwen_cap25))}
    if set(decoded)!=ids: raise ValueError("R61 decode must exactly cover selection IDs")
    base=expanded=fire_errors=0;improved=equal=worse=0;details=[]
    for sample_id in sorted(hard_ids,key=lambda x:(len(x),x)):
        ref=str(labels[sample_id]);texts=[str(canonical[sample_id][f"{source}_text"]) for source in BASE_SOURCES]+[values[sample_id] for values in views.values()];old=min(cer_stats(ref,text).errors for text in texts);new=cer_stats(ref,decoded[sample_id]).errors;base+=old;expanded+=min(old,new);fire_errors+=new;improved+=new<old;equal+=new==old;worse+=new>old;details.append({"id":sample_id,"nine_oracle_errors":old,"firered_errors":new,"expanded_oracle_errors":min(old,new)})
    gain=base-expanded;payload={"artifact_kind":"r61_firered_ctc_capacity_probe","schema_version":"v1","decision":"PROCEED_TO_FULL_OOF" if gain>=8 and improved>=4 else "REJECT","hard_rows":len(hard_ids),"nine_oracle_errors":base,"firered_errors":fire_errors,"expanded_oracle_errors":expanded,"oracle_gain_chars":gain,"improved_rows":improved,"equal_rows":equal,"worse_rows":worse,"details":details,"provenance":{"selection_sha256":_sha(args.selection),"labels_sha256":_sha(args.labels),"decode_sha256":_sha(args.decode_output)}};args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8",newline="\n");print(json.dumps({k:payload[k] for k in ("decision","oracle_gain_chars","improved_rows","equal_rows","worse_rows")},ensure_ascii=False));return 0


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True);d=sub.add_parser("decode");d.add_argument("--model-dir",type=Path,required=True);d.add_argument("--selection",type=Path,required=True);d.add_argument("--dataset-root",type=Path,required=True);d.add_argument("--output",type=Path,required=True);d.add_argument("--num-threads",type=int,default=2);d.set_defaults(func=decode);e=sub.add_parser("evaluate");e.add_argument("--selection",type=Path,required=True);e.add_argument("--labels",type=Path,required=True);e.add_argument("--canonical-input-jsonl",type=Path,required=True);e.add_argument("--qwen-hot",type=Path,required=True);e.add_argument("--qwen-nohot",type=Path,required=True);e.add_argument("--qwen-cap25",type=Path,required=True);e.add_argument("--decode-output",type=Path,required=True);e.add_argument("--output",type=Path,required=True);e.set_defaults(func=evaluate);return p.parse_args(argv)


if __name__=="__main__":
    args=parse_args();raise SystemExit(args.func(args))
