import json, shutil, glob, os

old_ds = "/home/lab/wy/Isaac-GR00T/my_data/unitree_g1.PickNPlace"   # 原101条数据集路径
new_ds = "/home/lab/wy/Isaac-GR00T/my_data/unitree_g1.PickNPlace2"   # 33条新数据路径
merged = "/home/lab/wy/Isaac-GR00T/my_data/unitree_g1.PickNPlace_merged"
offset = 101           # 偏移量

os.makedirs(os.path.join(merged, "data/chunk-000"), exist_ok=True)
os.makedirs(os.path.join(merged, "videos/chunk-000/observation.images.ego_view"), exist_ok=True)
os.makedirs(os.path.join(merged, "meta"), exist_ok=True)

# ---- 1. 拷贝原数据 ----
for f in glob.glob(os.path.join(old_ds, "data/chunk-000/*.parquet")):
    shutil.copy(f, os.path.join(merged, "data/chunk-000"))
for f in glob.glob(os.path.join(old_ds, "videos/chunk-000/observation.images.ego_view/*.mp4")):
    shutil.copy(f, os.path.join(merged, "videos/chunk-000/observation.images.ego_view"))

# ---- 2. 拷贝新数据并重命名 ----
for f in glob.glob(os.path.join(new_ds, "data/chunk-000/*.parquet")):
    old_id = int(os.path.basename(f).split("_")[-1].split(".")[0])
    new_id = old_id + offset
    shutil.copy(f, os.path.join(merged, f"data/chunk-000/episode_{new_id:06d}.parquet"))

for f in glob.glob(os.path.join(new_ds, "videos/chunk-000/observation.images.ego_view/*.mp4")):
    old_id = int(os.path.basename(f).split("_")[-1].split(".")[0])
    new_id = old_id + offset
    shutil.copy(f, os.path.join(merged, f"videos/chunk-000/observation.images.ego_view/episode_{new_id:06d}.mp4"))

# ---- 3. 合并 meta/episodes.jsonl ----
def load_jsonl(path): return [json.loads(l) for l in open(path)]
def save_jsonl(path, data): open(path, "w").writelines([json.dumps(d)+"\n" for d in data])

episodes_old = load_jsonl(os.path.join(old_ds, "meta/episodes.jsonl"))
episodes_new = load_jsonl(os.path.join(new_ds, "meta/episodes.jsonl"))
for ep in episodes_new:
    ep["episode_index"] += offset
save_jsonl(os.path.join(merged, "meta/episodes.jsonl"), episodes_old + episodes_new)

# ---- 4. 合并 tasks.jsonl ----
tasks_old = load_jsonl(os.path.join(old_ds, "meta/tasks.jsonl"))
tasks_new = load_jsonl(os.path.join(new_ds, "meta/tasks.jsonl"))
# 简单拼接（如果重复任务，需要人工去重）
save_jsonl(os.path.join(merged, "meta/tasks.jsonl"), tasks_old + tasks_new)

# ---- 5. modality.json & info.json ----
shutil.copy(os.path.join(old_ds, "meta/modality.json"), os.path.join(merged, "meta"))
shutil.copy(os.path.join(old_ds, "meta/info.json"), os.path.join(merged, "meta"))
