import json, os, time
from decord import VideoReader
ann = "qwen-vl-finetune/dataset/annotations_converted_fixed.jsonl"
data_root = "qwen-vl-finetune/dataset"
rec = []
with open(ann) as f:
    for i,line in enumerate(f,1):
        j = json.loads(line)
        base = j.get("data_path", data_root) or data_root
        videos = j.get("video")
        if not videos: continue
        if not isinstance(videos, list): videos=[videos]
        for rel in videos:
            p = os.path.join(base, rel)
            if not os.path.exists(p): continue
            t0=time.time()
            try:
                vr = VideoReader(p, num_threads=1)
                n = len(vr); fps = vr.get_avg_fps()
                dt=time.time()-t0
                rec.append((dt, n, fps, p))
            except Exception as e:
                rec.append((9999.0, -1, -1, f"{p}::{e}"))
rec.sort(reverse=True)  # 最慢在前
for r in rec[:30]:
    print(r)