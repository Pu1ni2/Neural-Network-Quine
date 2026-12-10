import base64
import json
import os
import subprocess
import sys

import numpy as np
import torch

# python export_data.py train   -> rerun the team's experiments into demo/build (about 15 min)
# python export_data.py pack    -> turn the results into demo/data/*.js for the web page
# python export_data.py         -> both

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.path.join(HERE, "build")
DATA = os.path.join(HERE, "data")
PYTHON = sys.executable


def vanilla_jobs():
    # the same runs as vanilla/RESULTS.md, each one its own process so they run side by side
    out = os.path.join(BUILD, "vanilla")
    jobs = []
    for exp in ["optimizers", "adamax", "hill", "regen"]:
        jobs.append(("default", [exp]))
    for beta in ["0.001", "0.01", "0.1", "1", "10"]:
        jobs.append(("beta" + beta, ["adamax", "regen", "--beta", beta]))
    for init, proj in [("lecun", "0.1"), ("lecun", "1"), ("he_uniform", "1")]:
        jobs.append((f"{init}_proj{proj}", ["adamax", "regen", "--init", init, "--proj-std", proj]))
    commands = []
    for folder, args in jobs:
        path = os.path.join(out, folder)
        os.makedirs(path, exist_ok=True)
        cmd = [PYTHON, "train.py"] + args + ["--device", "cpu", "--save-weights", "--out", path]
        log = os.path.join(path, "_".join(a for a in args if not a.startswith("-"))[:40] + ".log")
        commands.append((os.path.join(ROOT, "vanilla"), cmd, log))
    return commands


def one_layer_jobs():
    # the one-layer runs from vanilla-experiments/RESULTS.md (201,000 steps each)
    out = os.path.join(BUILD, "onelayer")
    os.makedirs(out, exist_ok=True)
    commands = []
    for n, epochs in [(10, 201000), (30, 67000), (100, 20100)]:
        for exact in [True, False]:
            for loss in ["paper", "relative"]:
                cmd = [PYTHON, "train.py", "adamax", "--layers", "1", "--proj-dim", str(n),
                       "--adamax-epochs", str(epochs), "--opt-log-every", str(epochs // 134),
                       "--loss", loss, "--device", "cpu", "--save-weights", "--out", out]
                if exact:
                    cmd.append("--exact-alpha")
                log = os.path.join(out, f"d{n}_{'exact' if exact else 'control'}_{loss}.log")
                commands.append((os.path.join(ROOT, "vanilla-experiments"), cmd, log))
    return commands


def copier_jobs():
    out = os.path.join(BUILD, "copier")
    os.makedirs(out, exist_ok=True)
    commands = []
    for lr, epochs in [("0.002", "100"), ("0.0005", "300")]:
        cmd = [PYTHON, os.path.abspath(__file__), "copier", lr, epochs]
        commands.append((HERE, cmd, os.path.join(out, f"lr{lr}_ep{epochs}.log")))
    return commands


def lineage_jobs():
    # Armita's regenerating quine on MNIST, from aux-quine-mnist/ (about 30 min)
    out = os.path.join(BUILD, "lineage")
    os.makedirs(out, exist_ok=True)
    cmd = [PYTHON, "lineage.py", "--out", out]
    return [(os.path.join(ROOT, "aux-quine-mnist"), cmd, os.path.join(out, "train.log"))]


def train():
    commands = vanilla_jobs() + one_layer_jobs() + copier_jobs() + lineage_jobs()
    running = []
    for cwd, cmd, log in commands:
        running.append((subprocess.Popen(cmd, cwd=cwd, stdout=open(log, "w"), stderr=subprocess.STDOUT), log))
    print("started", len(running), "runs")
    failed = 0
    for proc, log in running:
        if proc.wait() != 0:
            print("FAILED:", log)
            failed += 1
    print("all done," if not failed else f"{failed} failed,", "logs are next to the results in", BUILD)


def copier(lr, epochs):
    # retrain A (width 200, seed 0) exactly like replicate-other/experiment.py,
    # but also keep A's predictions every 10 epochs so the page can show the copy getting better
    sys.path.insert(0, os.path.join(ROOT, "replicate-other"))
    import experiment as ex

    lr, epochs, seed = float(lr), int(epochs), 0
    train_x, train_y, test_x, test_y = ex.load_mnist()
    torch.manual_seed(seed)
    b = ex.SmallMLP()
    ex.train_b(b, train_x, train_y)
    target = torch.nn.utils.parameters_to_vector(b.parameters()).detach()

    torch.manual_seed(seed)
    a = ex.Copier(len(target), width=200)
    opt = torch.optim.Adamax(a.parameters(), lr=lr)
    checkpoints = {0: a.predict_all()}
    for epoch in range(1, epochs + 1):
        for positions in torch.randperm(len(a.table)).split(ex.BATCH):
            loss = ((a(positions) - target[positions]) ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            checkpoints[epoch] = a.predict_all()
            m = ex.measure(checkpoints[epoch], target)
            print(f"epoch {epoch}  relative error {m['relative_error']:.4f}", flush=True)

    # the last copy must be the same one replicate-other saved
    folder = f"lr{lr:g}" + ("" if epochs == ex.EPOCHS else f"_ep{epochs}")
    saved = torch.load(os.path.join(ROOT, "replicate-other", "results", folder, "seed0", "a200.pt"))
    same = torch.equal(saved["target"], target) and torch.allclose(saved["pred"], checkpoints[epochs], atol=1e-6)
    print("matches the saved run:", same)
    accuracy = {e: ex.rebuild_b(p, test_x, test_y) for e, p in checkpoints.items()}
    torch.save({"target": target, "checkpoints": checkpoints, "accuracy": accuracy, "same": same},
               os.path.join(BUILD, "copier", f"lr{lr:g}_ep{epochs}.pt"))


def clean(x):
    # json can't hold nan or inf, and 6 digits are plenty for a chart
    if x is None or not np.isfinite(x):
        return None
    return float(f"{x:.6g}")


def history(path):
    # a list of {epoch, loss, ...} becomes {epoch: [...], loss: [...], ...}
    rows = json.load(open(path))
    keys = ["epoch", "loss", "rel_loss", "corr", "quotient", "quotient_zero", "rms_margin",
            "mean_abs_w", "pred_std", "w_std", "min_rel_loss", "cos_exact"]
    return {k: [clean(r[k]) for r in rows] for k in keys if k in rows[0]}


def floats32(t):
    return base64.b64encode(t.detach().cpu().numpy().astype("<f4").tobytes()).decode()


def floats16(t):
    return base64.b64encode(t.detach().cpu().numpy().astype("<f2").tobytes()).decode()


def theta(path):
    state = torch.load(path, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    return state["theta"]


def write_js(name, variable, data):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    with open(path, "w") as f:
        f.write(f"// made by export_data.py from our runs, do not edit\nconst {variable} = ")
        json.dump(data, f, separators=(",", ":"))
        f.write("\n")
    print(f"wrote {path}  {os.path.getsize(path) / 1e6:.2f} MB")


def pack():
    van = os.path.join(BUILD, "vanilla")
    runs = {"opt": {}, "beta": {}, "init": {}, "onelayer": {}}
    for name in ["sgd", "momentum", "adam", "adagrad", "adamax", "rmsprop"]:
        runs["opt"][name] = history(os.path.join(van, "default", f"opt_{name}.json"))
    for name in ["adamax_long", "hill_scratch", "hill_from_sgd", "hill_from_adamax", "regen_T1", "regen_T0"]:
        runs[name] = history(os.path.join(van, "default", name + ".json"))
    for beta in ["0.001", "0.01", "0.1", "1", "10"]:
        runs["beta"][beta] = {
            "adamax": history(os.path.join(van, "beta" + beta, f"adamax_long_beta{beta}.json")),
            "regen": history(os.path.join(van, "beta" + beta, f"regen_T1_beta{beta}.json")),
        }
    for init, proj in [("lecun", "0.1"), ("lecun", "1"), ("he_uniform", "1")]:
        folder = os.path.join(van, f"{init}_proj{proj}")
        tag = f"_{init}_proj{proj}"
        runs["init"][f"{init}_{proj}"] = {
            "adamax": history(os.path.join(folder, f"adamax_long{tag}.json")),
            "regen": history(os.path.join(folder, f"regen_T1{tag}.json")),
        }

    one = os.path.join(BUILD, "onelayer")
    weights = {}
    for n in [10, 30, 100]:
        for f in os.listdir(one):
            if f.endswith(f"_L1_d{n}.json"):
                loss = "relative" if "_relative" in f else "paper"
                alpha = "exact" if "_proj" in f else "control"
                key = f"{n}_{alpha}_{loss}"
                runs["onelayer"][key] = history(os.path.join(one, f))
                if "_proj" in f:
                    runs["onelayer"][key]["alpha"] = float(f.split("_proj")[1].split("_")[0])
                weights["onelayer_" + key] = floats32(theta(os.path.join(one, f[:-5] + ".pt")))
    write_js("runs.js", "RUNS", runs)

    # final weights of the runs the page loads, the browser makes the predictions itself
    for key, path in [("adamax30", "default/opt_adamax.pt"), ("sgd30", "default/opt_sgd.pt"),
                      ("adamax100", "default/adamax_long.pt"), ("regen_T1", "default/regen_T1.pt"),
                      ("lecun100", "lecun_proj0.1/adamax_long_lecun_proj0.1.pt"),
                      ("beta0.001", "beta0.001/adamax_long_beta0.001.pt")]:
        weights[key] = floats32(theta(os.path.join(van, path)))
    write_js("weights.js", "WEIGHTS", weights)

    # the copier: B's weights and A's copies every 10 epochs. the copies are stored as float16,
    # so the accuracy is measured on the float16 numbers too (the page then gets the same answer)
    sys.path.insert(0, os.path.join(ROOT, "replicate-other"))
    import experiment as ex
    train_x, train_y, test_x, test_y = ex.load_mnist()
    copies = {}
    target = None
    for lr, epochs in [("0.002", 100), ("0.0005", 300)]:
        saved = torch.load(os.path.join(BUILD, "copier", f"lr{lr}_ep{epochs}.pt"))
        assert saved["same"], "the copier rerun does not match replicate-other"
        target = saved["target"]
        steps = sorted(saved["checkpoints"])
        preds = [saved["checkpoints"][e].half().float() for e in steps]
        copies[lr] = {
            "epochs": steps,
            "pred": floats16(torch.cat(preds)),
            "accuracy": [round(ex.rebuild_b(p, test_x, test_y), 4) for p in preds],
            "relative_error": [clean(ex.measure(p, target)["relative_error"]) for p in preds],
            "corr": [clean(ex.measure(p, target)["corr"]) for p in preds],
        }
    seed0 = os.path.join(ROOT, "replicate-other", "results", "lr0.0005_ep300", "seed0")
    copier_data = {
        "target": floats32(target),
        "copies": copies,
        "b": json.load(open(os.path.join(seed0, "b.json"))),
        "noise": json.load(open(os.path.join(seed0, "noise.json"))),
    }
    write_js("copier.js", "COPIER", copier_data)

    # the 10,000 MNIST test digits, still gzipped (the page unzips them)
    mnist = {}
    for key, name in [("images", "t10k-images-idx3-ubyte.gz"), ("labels", "t10k-labels-idx1-ubyte.gz")]:
        with open(os.path.join(ROOT, "replicate-other", "data", name), "rb") as f:
            mnist[key] = base64.b64encode(f.read()).decode()
    write_js("mnist.js", "MNIST", mnist)
    pack_lineage()


def pack_lineage(path=os.path.join(BUILD, "lineage", "lineage.pt")):
    # Armita's regenerating quine: the image projection, M0's weights and the weights of its children M1 to M5.
    # the accuracies are worked out in float64 from the float32 numbers the page gets, like the page does
    sys.path.insert(0, os.path.join(ROOT, "aux-quine-mnist"))
    import lineage as lin
    saved = torch.load(path)
    family = lin.lineage(saved["weights"], saved["proj_coor"], 10)
    test_x = (lin.read_images("t10k-images-idx3-ubyte.gz") * 255).round().double() / 255
    test_y = lin.read_labels("t10k-labels-idx1-ubyte.gz")
    test_proj = test_x @ saved["proj_img"].double()
    accuracy = []
    for w in family:
        logits, _ = lin.quine_forward(w.double(), torch.zeros(len(test_x), 50, dtype=torch.float64), test_proj)
        accuracy.append(round((logits.argmax(dim=1) == test_y).double().mean().item(), 4))
    lineage = {
        "epochs": saved["epoch"],
        "seed": saved["seed"],
        "proj": floats32(saved["proj_img"]),
        "weights": floats32(torch.cat(family[:6])),
        "accuracy": accuracy,  # generations 0 to 10, only 0 to 5 were in the loss
        "log": saved["log"],
    }
    write_js("lineage.js", "LINEAGE", lineage)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step == "copier":
        copier(sys.argv[2], sys.argv[3])
    if step in ["train", "all"]:
        train()
    if step in ["pack", "all"]:
        pack()
    if step == "pack-lineage":
        pack_lineage()
