import glob
import torch

CHECKPOINT_DIR = "checkpoints"
AVG_PATH = f"{CHECKPOINT_DIR}/model_avg.pt"

paths = sorted(glob.glob(f"{CHECKPOINT_DIR}/epoch_*.pt"))
print("averaging:", paths)

states = [torch.load(p, map_location="cpu") for p in paths]
avg = {k: sum(s[k].float() for s in states) / len(states) for k in states[0]}

torch.save(avg, AVG_PATH)
print("saved:", AVG_PATH)