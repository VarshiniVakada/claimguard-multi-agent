"""Frozen, resumable supplied-annotated-evidence holdout evaluation.

Primary: complementary_fusion; secondary safety comparator: strict_consensus_fusion.
Uses the original 500-record AVeriTeC development JSON, excludes all 40 inspected
development cases. Not the official AVeriTeC task/score. No consumer API changes.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import evaluate_averitec as original
import evaluate_averitec_general as general
import evaluate_averitec_ablation as ablation
import calibrate_averitec_gateway as calibration
import evaluate_averitec_joint as joint
import evaluate_averitec_fusion as fusion

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"averitec_holdout"/"frozen_v1"
DATA=original.DEFAULT_DATA
PRIMARY="complementary_fusion"
SECONDARY="strict_consensus_fusion"
VARIANTS=("majority_baseline","fixed_nli","calibrated_nli","joint_llm","quote_gate",
          "disagreement_gate",PRIMARY,SECONDARY)
MODEL="llama3.2:3b"
OLLAMA_URL="http://localhost:11434"
CONFIG={"primary":PRIMARY,"secondary":SECONDARY,"embedding":ablation.EMBEDDING,
        "nli_model":ablation.NLI_MODELS["deberta"],"format":"answer",
        "nli_top_k":4,"joint_top_k":12,"fixed_thresholds":[.80,.80],
        "calibrated_thresholds":[.80,.55],"ollama_model":MODEL,
        "ollama_temperature":0,"ollama_seed":2027,"ollama_num_ctx":joint.MAX_CONTEXT,
        "ollama_num_predict":450,"nli_device":"cpu","json_schema":joint.SCHEMA,
        "majority_baseline":"CONTRADICTORY"}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def source_hashes():
    modules=(original,general,ablation,calibration,joint,fusion)
    paths=[Path(__file__).resolve()]+[Path(m.__file__).resolve() for m in modules]
    return {p.name:sha_bytes(p.read_bytes()) for p in paths}


def write_atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dataset():
    raw=DATA.read_bytes()
    digest=sha_bytes(raw)
    if digest!=general.EXPECTED_DATA_HASH:
        raise ValueError("dev.json hash differs from the original dataset.")
    records=json.loads(raw.decode("utf-8-sig"))
    if len(records)!=500:
        raise ValueError("Expected original 500 records.")
    selected,counts,excluded=general.select_cases(records,"holdout",0,2027)
    ids={r["case_id"] for r in selected}
    expected={f"AVD-{i:04}" for i in range(1,501)}-calibration.DEV_IDS
    if len(selected)!=460 or ids!=expected or excluded:
        raise ValueError("Holdout must be exactly the untouched 460 IDs; stop.")
    cases=[]
    for r in selected:
        raw_case=records[int(r["case_id"].split("-")[1])-1]
        cases.append({k:r[k] for k in ("case_id","claim","original_label","expected")}|
                     {"entries":ablation.passages(raw_case,r["case_id"],"answer")})
    return cases,digest


def development_revision():
    paths=sorted((ROOT/"results"/"averitec_ablation").glob("ablation_development_*_metrics.json"),
                 key=lambda p:p.stat().st_mtime,reverse=True)
    for p in paths:
        m=load_json(p)
        if set(m.get("selected_case_ids",[]))==calibration.DEV_IDS and "deberta" in m.get("model_metadata",{}):
            return m["model_metadata"]["deberta"].get("revision")
    return None


def freeze(cases,digest,root):
    path=root/"manifest.json"
    invariant={"experiment":"AVeriTeC custom held-out subset of labeled development data",
               "dataset_sha256":digest,"case_ids":[r["case_id"] for r in cases],
               "excluded_development_ids":sorted(calibration.DEV_IDS),
               "configuration":CONFIG,"source_sha256":source_hashes(),
               "development_deberta_revision":development_revision()}
    if path.exists():
        existing=load_json(path)
        for k,v in invariant.items():
            if existing.get(k)!=v:
                raise RuntimeError(f"Frozen manifest changed: {k}. Do not replace or edit this run.")
        return existing
    if root.exists() and any(root.iterdir()):
        raise RuntimeError("Output folder has files but no manifest. Stop to avoid mixing experiments.")
    manifest=invariant|{"reproducibility_notes":[
        "Original model artifacts were not fully pinned in all development logs. This run records NLI/embedding revisions where available and Ollama digest.",
        "No tuning on held-out results; primary and secondary policies already selected from the 40 known development cases.",
        "Raw annotated answers supplied; no original web retrieval, no official four-label/evidence score.",
        "Zero observed unsafe acceptance does not establish real-world safety."]}
    write_atomic(path,manifest)
    return manifest


def case_path(root,stage,cid):
    return root/stage/(cid+".json")


def cached(root,stage,case):
    path=case_path(root,stage,case["case_id"])
    if not path.exists():
        return None
    item=load_json(path)
    if item.get("case_id")!=case["case_id"] or item.get("expected")!=case["expected"] or item.get("original_label")!=case["original_label"]:
        raise RuntimeError(f"Cache mismatch: {path}")
    return item


def commit_stage_metadata(root,manifest,key,value):
    if key in manifest:
        if manifest[key]!=value:
            raise RuntimeError(f"Frozen {key} changed; stop, do not mix model versions.")
    else:
        manifest[key]=value
        write_atomic(root/"manifest.json",manifest)


def score_nli(cases,root,manifest):
    pending=[r for r in cases if cached(root,"nli_cache",r) is None]
    print(f"NLI stage: {len(cases)-len(pending)}/{len(cases)} already cached.",flush=True)
    if not pending:
        return
    from sentence_transformers import SentenceTransformer
    from importlib.metadata import version
    embedder=SentenceTransformer(ablation.EMBEDDING,device="cpu")
    try:
        embed_revision=embedder[0].auto_model.config._commit_hash
    except (AttributeError,IndexError,TypeError):
        embed_revision=None
    infer,meta=ablation.load_evaluator("deberta","cpu")
    if manifest["development_deberta_revision"] is not None and meta["revision"]!=manifest["development_deberta_revision"]:
        raise RuntimeError("DeBERTa revision does not match development evaluation.")
    identity={"model_name":meta["model_name"],"revision":meta["revision"],"label_map":meta["label_map"],
              "embedding_revision":embed_revision,"libraries":{p:version(p) for p in ("torch","transformers","sentence-transformers")}}
    commit_stage_metadata(root,manifest,"nli_identity",identity)
    done=len(cases)-len(pending)
    for r in pending:
        start=time.perf_counter()
        ranked=ablation.rank_evidence(embedder,r["claim"],r["entries"],12)
        probs=infer([(e["text"],r["claim"]) for e in ranked])
        if len(probs)!=len(ranked):
            raise RuntimeError("NLI output count mismatch.")
        evidence=[dict(e,**scores) for e,scores in zip(ranked,probs)]
        fixed=calibration.decide(evidence[:4],.80,.80)
        calibrated=calibration.decide(evidence[:4],.80,.55)
        row={"case_id":r["case_id"],"expected":r["expected"],"original_label":r["original_label"],
             "claim":r["claim"],"evidence":evidence,"fixed_nli":fixed,"calibrated_nli":calibrated,
             "nli_ms":round((time.perf_counter()-start)*1000,2)}
        write_atomic(case_path(root,"nli_cache",r["case_id"]),row)
        done+=1
        print(f"NLI {done}/{len(cases)} complete",flush=True)
    del infer,embedder


def ollama_identity():
    tags=joint.request_json(OLLAMA_URL+"/api/tags",timeout=10)
    matching=[m for m in tags.get("models",[]) if m.get("name",m.get("model"))==MODEL]
    if not matching:
        raise RuntimeError(f"Ollama model {MODEL} not installed. Start Ollama with the existing model.")
    digest=matching[0].get("digest")
    if not digest:
        raise RuntimeError("Ollama model digest is unavailable; cannot freeze identity.")
    version=joint.request_json(OLLAMA_URL+"/api/version",timeout=10).get("version")
    return {"model":MODEL,"digest":digest,"ollama_version":version}


def score_joint(cases,root,manifest):
    if any(cached(root,"nli_cache",r) is None for r in cases):
        raise RuntimeError("Run the NLI stage first.")
    pending=[r for r in cases if cached(root,"joint_cache",r) is None]
    done=len(cases)-len(pending)
    print(f"Joint evidence stage: {done}/{len(cases)} already cached.",flush=True)
    if not pending:
        return
    commit_stage_metadata(root,manifest,"ollama_identity",ollama_identity())
    for r in pending:
        nli=cached(root,"nli_cache",r)
        content,supplied=joint.prepare(nli)
        started=time.perf_counter()
        result=None; error=""; valid_s=[];valid_o=[];usage=None
        raw="ERROR";quote="ERROR";hybrid="ERROR"
        if supplied:
            payload={"model":MODEL,"messages":[{"role":"system","content":joint.SYSTEM},
                         {"role":"user","content":content}],"stream":False,"format":joint.SCHEMA,
                     "options":{"temperature":0,"seed":2027,"num_ctx":joint.MAX_CONTEXT,"num_predict":450}}
            # Transport/model-server errors are fatal and resumable, not silently
            # counted as verification decisions. Invalid generated JSON is ERROR.
            response=joint.request_json(OLLAMA_URL+"/api/chat",payload,240)
            usage={k:response.get(k) for k in ("prompt_eval_count","eval_count","total_duration","done_reason")}
            try:
                if response.get("done_reason")=="length":
                    raise ValueError("Model response truncated.")
                result=joint.validate_output(json.loads(response["message"]["content"]))
            except (ValueError,KeyError,TypeError) as exc:
                error=f"{type(exc).__name__}: {exc}"
        else:
            result={"verdict":"INSUFFICIENT","supporting":[],"opposing":[],"reason":"No available evidence."}
        if result is not None and not error:
            raw=result["verdict"]
            quote,valid_s,valid_o=joint.grounded_verdict(result,supplied)
            hybrid=joint.disagreement_gate(quote,nli["calibrated_nli"])
        row={"case_id":r["case_id"],"expected":r["expected"],"original_label":r["original_label"],
             "majority_baseline":"CONTRADICTORY","fixed_nli":nli["fixed_nli"],
             "calibrated_nli":nli["calibrated_nli"],"joint_llm":raw,"quote_gate":quote,
             "disagreement_gate":hybrid,
             PRIMARY:fusion.fusion(nli["calibrated_nli"],quote),
             SECONDARY:fusion.fusion(nli["calibrated_nli"],quote,strict=True),
             "nli_ms":nli["nli_ms"],"ollama_ms":round((time.perf_counter()-started)*1000,2),
             "error":error,"verifier":result,"valid_support_quotes":valid_s,
             "valid_oppose_quotes":valid_o,"usage":usage}
        write_atomic(case_path(root,"joint_cache",r["case_id"]),row)
        done+=1
        print(f"Joint {done}/{len(cases)} complete",flush=True)


def report(cases,root):
    rows=[cached(root,"joint_cache",r) for r in cases]
    if any(r is None for r in rows):
        raise RuntimeError("Finish all 460 cases before reporting aggregate metrics.")
    summaries={v:joint.metrics(rows,v) for v in VARIANTS}
    # Preserve original four-label subgroup performance under the mapped task.
    for v,result in summaries.items():
        by_label={}
        for label in original.LABELS:
            group=[r for r in rows if r["original_label"]==label]
            correct=sum(r[v]==r["expected"] for r in group)
            by_label[label]={"cases":len(group),"correct":correct,
                             "accuracy":correct/len(group) if group else None,
                             "prediction_counts":dict(Counter(r[v] for r in group))}
        result["per_original_label"]=by_label
    csv_path=root/"holdout_predictions.csv"
    columns=["case_id","original_label","expected",*VARIANTS,"nli_ms","ollama_ms","error"]
    tmp=csv_path.with_suffix(".csv.tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for row in rows:
            w.writerow({k:row[k] for k in columns})
    os.replace(tmp,csv_path)
    result={"experiment":"Frozen 460-record custom holdout, supplied annotated gold answers",
            "primary_policy":PRIMARY,"secondary_safety_policy":SECONDARY,
            "cases":len(rows),"label_distribution":dict(Counter(r["expected"] for r in rows)),
            "original_label_distribution":dict(Counter(r["original_label"] for r in rows)),
            "manifest_sha256":sha_bytes((root/"manifest.json").read_bytes()),
            "configuration":CONFIG,"variants":summaries,
            "average_cached_nli_ms":sum(r["nli_ms"] for r in rows)/len(rows),
            "average_joint_ollama_ms":sum(r["ollama_ms"] for r in rows)/len(rows),
            "notes":["460 previously unused records from the original labeled development split, not official blind test.",
                     "Original four labels mapped to three. PARTIAL and ERROR count as strict mismatches.",
                     "Mapped majority baseline is fixed to CONTRADICTORY, chosen on development.",
                     "Quote and URL checks are syntactic; no source authentication.",
                     "The original consumer ClaimGuard Gateway is unchanged.",
                     "Report these results even if worse than development; do not tune on this holdout."]}
    write_atomic(root/"holdout_metrics.json",result)
    print("FULL HOLDOUT COMPLETE — 460 cases")
    for v,s in summaries.items():
        print(f"{v}: accuracy={s['accuracy']:.2%}; macro F1={s['macro_f1']:.2%}; "
              f"unsafe={s['unsafe_count']}/{s['unsafe_denominator_completed']}; failed={s['failed']}")
    print("Metrics saved:",root/"holdout_metrics.json")
    print("Predictions saved:",csv_path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--stage",choices=("all","nli","joint"),default="all")
    args=p.parse_args()
    try:
        cases,digest=dataset()
        print("Frozen primary: complementary_fusion; safety comparator: strict_consensus_fusion.")
        print("460 custom holdout cases. All 40 inspected development IDs excluded.")
        print("No consumer Gateway changes. No interim accuracy calculations.")
        if args.dry_run:
            print("Original labels:",dict(Counter(r["original_label"] for r in cases)))
            print("Mapped labels:",dict(Counter(r["expected"] for r in cases)))
            print("Dry run complete. No model loads, API calls or frozen-run writes.")
            return
        if (OUT/"holdout_metrics.json").exists():
            print("Full holdout report already exists:",OUT/"holdout_metrics.json")
            print("Do not rerun to chase a better result.")
            return
        manifest=freeze(cases,digest,OUT)
        if args.stage in ("all","nli"):
            score_nli(cases,OUT,manifest)
        if args.stage in ("all","joint"):
            score_joint(cases,OUT,manifest)
            report(cases,OUT)
        else:
            print("NLI stage finished. Run again with --stage joint.")
    except KeyboardInterrupt:
        p.exit(130,"\nPaused. Completed case files retained. Rerun the same command to resume.\n")
    except Exception as exc:
        p.exit(1,f"\nStopped: {type(exc).__name__}: {exc}\nCompleted cases retained, if any. Correct only operational issues and resume. Do not tune on holdout.\n")

if __name__=="__main__":
    main()
