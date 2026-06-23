"""
t2i_quality_eval_V1.1 — 子进程分批评测, 进程退出自动回收显存
"""
import os, json, csv, sys, glob, subprocess
from datetime import datetime
from statistics import mean
from collections import defaultdict

CONFIG = {
    "BENCHMARK_JSON": "./benchmark_outputs/benchmark_result.json",
    "OUTPUT_DIR": "./quality_eval_outputs",
    "METRIC_BATCH_SIZE": 3,
    "METRICS": {
        "CLIPScore":        {"cn":"CLIP","range":"[0~0.3,↑]","note":"语义匹配|[0~0.3]↑","desc":"0~0.3"},
        "FGA_BLIP2Score":   {"cn":"FGA-BLIP2","range":"[0~5,↑]","note":"细粒度对齐|[0~5]↑","desc":"0~5"},
        "VQAScore":         {"cn":"VQA","range":"[0~1,↑]","note":"问答一致性|[0~1]↑","desc":"0~1"},
        "HPSv2.1Score":     {"cn":"HPSv2.1","range":"[0~0.3,↑]","note":"人类偏好|[0~0.3]↑","desc":"0~0.3"},
        "ImageRewardScore": {"cn":"ImageReward","range":"[-3~1,↑]","note":"奖励模型|[-3~1]↑","desc":"-3~1"},
        "MPS":              {"cn":"MPS","range":"[0~15,↑]","note":"多维综合|[0~15]↑","desc":"0~15"},
    },
    "MODEL_ID": "ERNIE-Image",
}

BATCH_WORKER = r"""
import json, os, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from evalscope import TaskConfig, run_task
def main():
    args = json.loads(sys.argv[1])
    tc = TaskConfig(
        model_id=args["model_id"], datasets=["general_t2i"],
        dataset_args={"general_t2i": {"metric_list": args["metrics"], "dataset_id": args["jsonl"], "pretty_name": args["name"]}},
        eval_batch_size=4, work_dir=args["work_dir"],
    )
    try:
        result = run_task(task_cfg=tc)
        report = result.get("general_t2i")
        if report:
            scores = {m.name: round(m.score, 4) for m in report.metrics}
            print(json.dumps(scores))
        else:
            print("{}")
    except Exception as e:
        print(json.dumps({"error": str(e)}))
if __name__ == "__main__":
    main()
"""

# ============================================================
def extract_pairs(bp):
    with open(bp, encoding="utf-8") as f: data = json.load(f)
    res = data.get("results", [])
    fw = data.get("environment", {}).get("framework", "Unknown")
    print(f"框架: {fw}  |  共 {len(res)} 条")
    ents, meta, seen = [], {}, set()
    for r in res:
        if r.get("is_first_run"): continue
        p, ip, rn = r.get("prompt",""), r.get("image_path",""), r.get("run_name","")
        if not p or not ip: continue
        cn = rn.rsplit("_",2)[0] if len(rn.rsplit("_",2)) >= 3 else rn
        meta.setdefault(cn, {"h":r.get("height"),"w":r.get("width"),"s":r.get("steps"),"g":r.get("guidance_scale")})
        if (cn,p,rn) in seen: continue; seen.add((cn,p,rn))
        ents.append({"id":rn,"prompt":p,"image_path":ip,"config_name":cn,"tags":[],"dataset_name":"custom_t2i"})
    print(f"有效: {len(ents)} 条  |  用例: {len(meta)} 个")
    return ents, meta, fw

def write_jsonl(ents, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,"w",encoding="utf-8") as f:
        for e in ents: f.write(json.dumps(e,ensure_ascii=False)+"\n")

def _recover(wd, mkeys):
    pd = os.path.join(wd, "predictions")
    if not os.path.isdir(pd): return {}
    by_m = defaultdict(list)
    for fp in glob.glob(os.path.join(pd,"**","*.jsonl"), recursive=True):
        for line in open(fp,encoding="utf-8"):
            try:
                row = json.loads(line.strip())
                for k,v in row.items():
                    if "score" in k.lower() and isinstance(v,(int,float)):
                        by_m[k].append(v)
            except: pass
    return {k:round(mean(v),4) for k,v in by_m.items() if k in mkeys} if by_m else {}

def run_batch(jl_path, mkeys, cn, wd):
    """子进程, stdout 实时透传, 最后一行 JSON 为结果"""
    args = json.dumps({"model_id":f"{CONFIG['MODEL_ID']}_{cn}","metrics":mkeys,"jsonl":os.path.abspath(jl_path),"name":cn,"work_dir":os.path.abspath(wd)})
    proc = subprocess.Popen(
        [sys.executable,"-c",BATCH_WORKER,args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    last = None
    for line in proc.stdout:
        line = line.rstrip()
        if line: print(f"    {line}")
        if line.startswith("{") and line.endswith("}"): last = line
    proc.wait(timeout=3600)
    if proc.returncode != 0:
        print(f"    子进程退出码 {proc.returncode}")
        return _recover(wd, mkeys)
    if last:
        try: return json.loads(last)
        except json.JSONDecodeError: pass
    return _recover(wd, mkeys)

def evaluate_batched(ents, meta, od, fw):
    """外层: 指标批次 (模型只加载一次); 内层: 按 config 评测"""
    groups = defaultdict(list)
    for e in ents: groups[e["config_name"]].append(e)
    all_mk = list(CONFIG["METRICS"].keys())
    bs = CONFIG.get("METRIC_BATCH_SIZE", 3)
    batches = [all_mk[i:i+bs] for i in range(0,len(all_mk),bs)]
    print(f"\n指标批次: {len(batches)} 批 (每批 {bs} 个)")
    for i,mb in enumerate(batches): print(f"  批{i+1}: {mb}")

    scores = {cn:{"config_name":cn,"num_images":len(ents2)} for cn,ents2 in groups.items()}

    for bi, mkeys in enumerate(batches):
        print(f"\n{'='*60}")
        print(f"指标批次 {bi+1}/{len(batches)}: {mkeys}")
        print(f"{'='*60}")

        for cn, ents2 in groups.items():
            tmp = os.path.join(od, f"_tmp_{cn}.jsonl"); write_jsonl(ents2, tmp)
            bo = os.path.join(od, f"{cn}_b{bi}")
            print(f"  [{cn}] ({len(ents2)} 张)")
            bs2 = run_batch(tmp, mkeys, cn, bo)
            if bs2 and "error" not in str(bs2):
                scores[cn].update(bs2)
            else:
                print(f"    [警告] {cn} 本批无分数")
            try: os.remove(tmp)
            except: pass

    return scores

def write_report(scores, od, fw):
    os.makedirs(od, exist_ok=True)
    mc = CONFIG["METRICS"]
    cn_map = {"config_name":"测试用例","num_images":"图片数","error":"错误"}
    notes = {}
    for k,c in mc.items(): cn_map[k]=f"{c['cn']}\n{c['range']}"; notes[k]=c["note"]
    keys = ["config_name","num_images"] + list(mc.keys()) + ["error"]
    cp = os.path.join(od, "quality_report.csv")
    with open(cp,"w",newline="",encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([cn_map.get(k,k) for k in keys])
        w.writerow(keys)
        w.writerow([notes.get(k,"") for k in keys])
        for cn in sorted(scores): w.writerow([scores[cn].get(k,"") for k in keys])
    print(f"\nCSV: {cp}")
    jp = os.path.join(od, "quality_report.json")
    rep = {"framework":fw,"timestamp":str(datetime.now()),"metric_notes":{k:c["desc"] for k,c in mc.items()},"configs":scores}
    with open(jp,"w",encoding="utf-8") as f: json.dump(rep,f,indent=2,ensure_ascii=False)
    print(f"JSON: {jp}\nEvalScope 原始报告保留在 config 子目录。")

def main():
    print("="*70+"\nt2i_quality_eval V1.1 — 子进程分批评测\n"+"="*70)
    bp, od = CONFIG["BENCHMARK_JSON"], CONFIG["OUTPUT_DIR"]
    ents, meta, fw = extract_pairs(bp)
    if not ents: print("无有效数据"); sys.exit(1)
    write_jsonl(ents, os.path.join(od,"all_prompts.jsonl"))
    print(f"\n按 {len(meta)} 个用例评测...")
    sc = evaluate_batched(ents, meta, od, fw)
    write_report(sc, od, fw)
    print(f"\n{'='*70}\n完成! {od}\n{'='*70}")

if __name__ == "__main__": main()