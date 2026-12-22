"""Train a nanoTabPFN (baseline or CatMix prior), resumable in time-boxed chunks.
usage: python src/train_nano.py --variant base|catmix [--steps 2500] [--budget 1100]
Same model, same seed, same prior tables, same steps; only the variant differs."""
import argparse, json, os, time, random
import numpy as np, torch, schedulefree
from torch import nn
from nano_model import NanoTabPFNModel
from nano_train import PriorDumpDataLoader
from catprior import CatMixLoader

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True)
ap.add_argument("--steps", type=int, default=2500)
ap.add_argument("--budget", type=float, default=1100, help="seconds of training per invocation")
ap.add_argument("--h5", default="data/300k_150x5_2.h5")
ap.add_argument("--out", default="ckpt")
a = ap.parse_args()
torch.manual_seed(0); np.random.seed(0); random.seed(0)
torch.set_num_threads(int(os.environ.get("NT","2")))
BS, LR = 32, 4e-3
os.makedirs(a.out, exist_ok=True)
ck, log = f"{a.out}/{a.variant}.pt", f"{a.out}/{a.variant}_log.jsonl"
model = NanoTabPFNModel(embedding_size=96, num_attention_heads=4, mlp_hidden_size=192, num_layers=3, num_outputs=2)
opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=LR, weight_decay=0.0)
step0, rng_state = 0, None
if os.path.exists(ck):
    s = torch.load(ck, weights_only=False)
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step0 = s["step"]; rng_state = s.get("rng")
if step0 >= a.steps:
    print("already done", step0); raise SystemExit
Loader = CatMixLoader if a.variant in ("catmix", "binonly") else PriorDumpDataLoader
kw = dict(p_cat=0.5, seed=step0, shuffle_codes=(a.variant == "catmix")) if a.variant != "base" else {}
data = Loader(a.h5, num_steps=a.steps - step0, batch_size=BS, device="cpu", **kw)
data.pointer = step0 * BS                      # resume exactly where we stopped
crit = nn.CrossEntropyLoss(); model.train(); opt.train()
t0, step = time.time(), step0
for full in data:
    sp = full["train_test_split_index"]
    out = model((full["x"], full["y"][:, :sp]), train_test_split_index=sp)
    tgt = full["y"][:, sp:].reshape(-1).long()
    loss = crit(out.reshape(-1, out.shape[-1]), tgt)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); opt.zero_grad()
    step += 1
    if step % 25 == 0:
        with open(log, "a") as f: f.write(json.dumps(dict(step=step, loss=loss.item(), t=time.time() - t0)) + "\n")
        print(step, round(loss.item(), 4), round(time.time() - t0), flush=True)
    if step % 100 == 0:
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step), ck)
    if time.time() - t0 > a.budget or step >= a.steps:
        break
model.eval(); opt.eval()                        # schedule-free: eval weights
torch.save(dict(model=model.state_dict(), step=step), f"{a.out}/{a.variant}_eval_step{step}.pt")
model.train(); opt.train()
torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step), ck)
print("saved", step, "/", a.steps)
