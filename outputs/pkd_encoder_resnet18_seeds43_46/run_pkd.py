from pathlib import Path
import sys
import json
import random
import time

import numpy as np
import argparse, hashlib, os, platform, tempfile, transformers
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet34_Weights, resnet34
from torchvision.ops import box_convert, box_iou
from transformers import AutoConfig, AutoModelForObjectDetection
from itertools import islice

ROOT = Path(__file__).resolve().parents[2]
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "students/anna_student_resnet18/src"))

from src.data.transforms import build_train_transforms
from src.utils.checkpoint import load_checkpoint
from sixray_student.config import CLASS_NAMES, IMAGE_SIZE, GRID_SIZE, NUM_BOXES, BBOX_ENCODING
from sixray_student.data import SixRayStudentDataset, detection_collate_fn
from sixray_student.model import build_student_model
from sixray_student.target_encoder import encode_targets_yolo
from sixray_student.losses import yolo_loss, split_predictions
from sixray_student.metrics import evaluate_map
from sixray_student.train_utils import make_grad_scaler, autocast_context, step_scheduler_after_amp, evaluate_loss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
METHOD = "pkd_encoder"                    # distillation method of this notebook
STUDENT = "resnet18"                  # "resnet18" or "resnet34"
SEEDS = [43, 44, 45, 46]
AUGMENT = True                        # teacher augmentation of notebook 04, as in the kd_aug runs
RUN_CONTROL = STUDENT != "resnet18"   # Anna's control runs exist only for ResNet-18

EPOCHS = 50
BATCH_SIZE = 2
NUM_WORKERS = 2
LR = 1e-4
WEIGHT_DECAY = 1e-4
MIN_LR = 1e-6
GRAD_CLIP = 1.0
KD_WEIGHT = 1.0
SCORE_THRESHOLD, NMS_IOU, MAX_DETECTIONS = 0.001, 0.5, 100

RUN_TRAINING = True       # runs already finished are skipped; interrupted runs continue from their last epoch
RUN_EVALUATION = True     # full validation and test evaluation of the best checkpoint of every run

# Anna's protocol: one config per seed (split, data paths, teacher, initial student state, adapter seed)
CONFIG_FILES = {
    seed: ROOT / "configs" / ("augmentation_ablation.json" if seed == 42 else f"augmentation_ablation_seed{seed}.json")
    for seed in SEEDS
}
# Evaluation files of Anna's runs (control_aug, kd_aug, ...), read only for the comparison
REFERENCE_EVAL_DIR = ROOT / "outputs/augmentation_five_seeds_20261126/evaluation"
OUTPUT_DIR = Path(__file__).resolve().parent

SUFFIX = "_aug" if AUGMENT else "_no_aug"
VARIANTS = ([f"control{SUFFIX}"] if RUN_CONTROL else []) + [f"{METHOD}{SUFFIX}"]

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = True     # as in Anna's training; evaluation sets it per split

print("Student:", STUDENT, "| seeds:", SEEDS, "| variants:", VARIANTS)
print("Output:", OUTPUT_DIR)
PATH_KEYS = ("split_path", "images_dir", "train_json", "eval_json", "test_json", "test_images_dir",
             "teacher_path", "initial_state_path")


def load_config(seed):
    # Anna's reader when available; otherwise the JSON file with paths taken relative to the repository.
    try:
        from sixray_student.protocol import read_config
        config = read_config(CONFIG_FILES[seed], ROOT)
    except ImportError:
        config = json.loads(CONFIG_FILES[seed].read_text(encoding="utf-8"))
        for key in PATH_KEYS:
            if key in config and not Path(config[key]).is_absolute():
                config[key] = str(ROOT / config[key])
    missing = [key for key in PATH_KEYS + ("adapter_seed",) if key not in config]
    if missing:
        raise KeyError(f"{CONFIG_FILES[seed]} has no {missing}")
    return config


def load_teacher(path):
    # The full state dict saved next to the Hugging Face files holds every decoder head; model.safetensors
    # may miss the heads of decoder layers 1-5. Anna's loader is used only if that file is not there.
    path = Path(path)
    full = path / "model_full_weights.pt"
    if not full.exists():
        _, model, _ = load_checkpoint(path, device=DEVICE, strict=True)
        return model.requires_grad_(False).eval()
    model = AutoModelForObjectDetection.from_config(AutoConfig.from_pretrained(path, local_files_only=True))
    state = torch.load(full, map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        # State dict written by an older Transformers release: same renames as src.utils.checkpoint.
        renames = [("model.encoder.encoder.", "model.encoder.aifi."), (".self_attn.out_proj.", ".self_attn.o_proj."),
                   (".fc1.", ".mlp.fc1."), (".fc2.", ".mlp.fc2.")]
        renamed = {}
        for key, value in state.items():
            for old, new in renames:
                key = key.replace(old, new)
            renamed[key] = value
        model.load_state_dict(renamed, strict=True)
    return model.to(DEVICE).requires_grad_(False).eval()


class ResNet34Backbone(nn.Module):
    # Same interface as the ResNet-18 backbone of sixray_student: [B, 512, 20, 20] for a 640x640 image.
    def __init__(self, pretrained=True):
        super().__init__()
        resnet = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


def build_student(pretrained=False):
    # ResNet-18 student of sixray_student; for ResNet-34 the same head on a ResNet-34 backbone.
    student = build_student_model(pretrained_backbone=pretrained and STUDENT == "resnet18")
    if STUDENT == "resnet34":
        student.backbone = ResNet34Backbone(pretrained)
    elif STUDENT != "resnet18":
        raise ValueError(f"unknown student {STUDENT}")
    return student


def initial_state_path(seed):
    # ResNet-18: Anna's saved state of the seed. ResNet-34: ImageNet backbone + head seeded with the seed, saved once.
    if STUDENT == "resnet18":
        return Path(configs[seed]["initial_state_path"])
    path = OUTPUT_DIR / "initial_states" / f"initial_student_{STUDENT}_seed{seed}.pth"
    if not path.exists():
        torch.manual_seed(seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(build_student(pretrained=True).state_dict(), path)
    return path


def find_maps(output):
    # Every 4-D float tensor inside a (nested) module output, in order.
    if torch.is_tensor(output):
        return [output] if output.dim() == 4 and output.is_floating_point() else []
    if isinstance(output, dict):
        output = list(output.values())
    if isinstance(output, (list, tuple)):
        return [m for item in output for m in find_maps(item)]
    return []


class EncoderDone(Exception):
    # Raised by the hook to stop the teacher after the encoder: the decoder is not needed here.
    pass


def keep_encoder_output(module, inputs, output):
    encoder_maps["maps"] = find_maps(output)
    raise EncoderDone


@torch.no_grad()
def teacher_encoder_map(images, grid):
    encoder_maps.clear()
    try:
        teacher(pixel_values=images)
    except EncoderDone:
        pass
    matches = [m for m in encoder_maps["maps"] if tuple(m.shape[-2:]) == tuple(grid)]
    if not matches:
        raise RuntimeError(f"No {tuple(grid)} map among {[tuple(m.shape) for m in encoder_maps['maps']]}")
    return matches[-1]


def standardize(x):
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    std = x.std(dim=(0, 2, 3), keepdim=True)
    return (x - mean) / (std + 1e-6)


def distillation_terms(images, targets, encoded, features, predictions, adapter):
    target = teacher_encoder_map(images, features.shape[-2:])
    with torch.autocast(DEVICE.type, enabled=False):
        loss = (standardize(adapter(features.float())) - standardize(target.float())).pow(2).mean() / 2
    return loss, {}, {}



def setup():
    global configs, config, train_data, val_data, test_data, train_loader, val_loader, test_loader, teacher, encoder_maps, ADAPTER, STUDENT_CHANNELS, TEACHER_CHANNELS, LOGGED
    configs = {seed: load_config(seed) for seed in SEEDS}
    config = configs[SEEDS[0]]
    for seed,cfg in configs.items():
        ref = json.loads((REFERENCE_EVAL_DIR.parent / "configs" / f"seed_{seed}.json").read_text())
        assert cfg["expected_sha256"] == ref["expected_sha256"] and cfg["adapter_seed"] == ref["adapter_seed"]
        for key in PATH_KEYS:
            assert Path(cfg[key]).samefile(ref[key]), key
        for part in ("val","test"):
            result=json.loads((REFERENCE_EVAL_DIR/f"seed_{seed}_control_aug_{part}.json").read_text())
            assert result["split_sha256"] == cfg["expected_sha256"]["split_path"]
    split = json.loads(Path(config["split_path"]).read_text(encoding="utf-8"))
    train_transform = build_train_transforms(flip_p=0.5, vflip_p=0.5, brightness=0.2, contrast=0.2,
                                             enabled=True) if AUGMENT else None
    try:
        train_data = SixRayStudentDataset(config["images_dir"], config["train_json"], split["train_indices"],
                                          transform=train_transform)
    except TypeError as error:
        raise RuntimeError("This notebook needs the sixray_student version whose SixRayStudentDataset "
                           "takes transform=... (used for the kd_aug runs)") from error
    val_data = SixRayStudentDataset(config["images_dir"], config["eval_json"], split["val_indices"], transform=None)
    test_data = SixRayStudentDataset(config["test_images_dir"], config["test_json"], split["test_indices"], transform=None)
    
    # The generators are re-seeded at the start of every run.
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              collate_fn=detection_collate_fn, generator=torch.Generator())
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            collate_fn=detection_collate_fn)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                             collate_fn=detection_collate_fn)
    print("Train / validation / test:", len(train_data), len(val_data), len(test_data))
    teacher = load_teacher(config['teacher_path'])
    encoder_maps = {}
    if not getattr(teacher.model.encoder, "_kd_hooked", False):
        teacher.model.encoder.register_forward_hook(keep_encoder_output)
        teacher.model.encoder._kd_hooked = True
    
    
    with torch.no_grad():
        dummy = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
        probe = build_student().to(DEVICE).eval()
        STUDENT_CHANNELS = probe.backbone(probe.normalizer(dummy)).shape[1]
        TEACHER_CHANNELS = teacher_encoder_map(dummy, (GRID_SIZE, GRID_SIZE)).shape[1]
        del probe
    print("student channels:", STUDENT_CHANNELS, "| teacher encoder channels:", TEACHER_CHANNELS)   # 512 and 256
    
    ADAPTER = lambda: nn.Conv2d(STUDENT_CHANNELS, TEACHER_CHANNELS, kernel_size=1, bias=False)
    METHOD_NAME = "PKD (encoder)"
    LOGGED = []

def save_atomic(obj, path):
    tmp = path.with_suffix('.partial')
    torch.save(obj, tmp)
    tmp.replace(path)

def train_epoch(student, adapter, optimizer, scaler, scheduler, use_kd):
    student.train()
    if adapter is not None:
        adapter.train()
    sums, counts = {}, {}
    for images, targets in train_loader:
        images = images.to(DEVICE, non_blocking=True)
        encoded = encode_targets_yolo(targets=targets, image_size=IMAGE_SIZE, grid_size=GRID_SIZE,
                                      num_boxes=NUM_BOXES, device=DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device=DEVICE, use_amp=True):
            features = student.backbone(student.normalizer(images))
            predictions = student.head(features)
            detection_loss, parts = yolo_loss(predictions, encoded)
            if use_kd:
                kd_loss, kd_parts, kd_counts = distillation_terms(images, targets, encoded, features, predictions, adapter)
            else:
                kd_loss, kd_parts, kd_counts = torch.zeros((), device=DEVICE), {}, {}
        loss = detection_loss + KD_WEIGHT * kd_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], GRAD_CLIP)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale()
        step_scheduler_after_amp(scheduler, scale_before, scale_after, len(train_loader))

        logs = {"total_loss": float(loss.detach()), "detection_loss": parts["total_loss"],
                "objectness_loss": parts["objectness_loss"], "bbox_loss": parts["bbox_loss"],
                "class_loss": parts["class_loss"], "kd_loss": float(kd_loss.detach()), **kd_parts}
        for key, value in logs.items():
            sums[key] = sums.get(key, 0.0) + value
        for key, value in {**kd_counts, "successful_updates": int(scale_after >= scale_before),
                           "amp_skips": int(scale_after < scale_before)}.items():
            counts[key] = counts.get(key, 0) + value
    metrics = {key: value / len(train_loader) for key, value in sums.items()}
    metrics.update(counts)
    return metrics


def validate(student, loader):
    return evaluate_map(student, loader, DEVICE, confidence_threshold=SCORE_THRESHOLD, nms_iou_threshold=NMS_IOU,
                        max_detections=MAX_DETECTIONS, use_amp=False, original_coordinates=True)


def run_dir(seed, variant):
    return OUTPUT_DIR / f"seed_{seed}" / variant


def train_run(seed, variant, stop_after=EPOCHS):
    directory = run_dir(seed, variant)
    history_path = directory / "history.json"
    if (directory / "student_last.pth").exists() and len(torch.load(directory / "student_last.pth", map_location="cpu", weights_only=False)["history"]) >= EPOCHS:
        print(f"seed {seed} {variant}: already complete")
        return
    directory.mkdir(parents=True, exist_ok=True)
    use_kd = not variant.startswith("control")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    student = build_student().to(DEVICE)
    student.load_state_dict(torch.load(initial_state_path(seed), map_location=DEVICE, weights_only=True))
    adapter = None
    parameters = list(student.parameters())
    if use_kd and ADAPTER is not None:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if DEVICE.type == "cuda" else []):
            torch.manual_seed(configs[seed]["adapter_seed"])
            adapter = ADAPTER().to(DEVICE)
        parameters += list(adapter.parameters())
    train_loader.generator.manual_seed(seed)
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=MIN_LR)
    scaler = make_grad_scaler(DEVICE)

    history, best_map, last_path = [], -1.0, directory / "student_last.pth"
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        student.load_state_dict(state["model_state_dict"])
        if adapter is not None:
            adapter.load_state_dict(state["adapter_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        train_loader.generator.set_state(state["loader_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        history, best_map = state["history"], state["best_map"]
        print(f"seed {seed} {variant}: resuming after epoch {len(history)}")

    for epoch in range(len(history) + 1, stop_after + 1):
        started = time.monotonic()
        train_metrics = train_epoch(student, adapter, optimizer, scaler, scheduler, use_kd)
        validation = validate(student, val_loader)
        history.append({"seconds": time.monotonic() - started, "epoch": epoch, "train": train_metrics, "validation": validation})
        if validation["map"] > best_map:
            best_map = validation["map"]
            save_atomic({
                "epoch": epoch, "model_state_dict": student.state_dict(),
                "adapter_state_dict": adapter.state_dict() if adapter is not None else None,
                "validation": validation, "class_names": CLASS_NAMES, "student": STUDENT,
                "image_size": IMAGE_SIZE, "grid_size": GRID_SIZE, "num_classes": len(CLASS_NAMES),
                "num_boxes": NUM_BOXES, "bbox_encoding": BBOX_ENCODING, "best_checkpoint_metric": "map",
                "method": METHOD if use_kd else "control", "seed": seed, "augment": AUGMENT,
                "initial_state_path": str(initial_state_path(seed)),
            }, directory / "student_best_map.pth")
        history_path.write_text(json.dumps(history, indent=2))
        torch.save({
            "model_state_dict": student.state_dict(),
            "adapter_state_dict": adapter.state_dict() if adapter is not None else None,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "cuda_rng": torch.cuda.get_rng_state_all(), "loader_rng": train_loader.generator.get_state(), "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "history": history, "best_map": best_map,
        }, directory / "student_last.tmp")
        (directory / "student_last.tmp").replace(last_path)
        extra = "".join(f", {key}={train_metrics[key]:.4f}" for key in LOGGED if key in train_metrics)
        print(f"seed {seed} {variant} {epoch}/{EPOCHS}: detection={train_metrics['detection_loss']:.4f}, "
              f"KD={train_metrics['kd_loss']:.4f}{extra}, val mAP={validation['map']:.4f}, "
              f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
def evaluate_run(seed, variant):
    directory = run_dir(seed, variant)
    history_path = directory / "history.json"
    if not history_path.exists() or len(json.loads(history_path.read_text())) < EPOCHS:
        print(f"seed {seed} {variant}: training not finished, not evaluated")
        return
    checkpoint = torch.load(directory / "student_best_map.pth", map_location="cpu", weights_only=False)
    student = build_student().to(DEVICE)
    student.load_state_dict(checkpoint["model_state_dict"], strict=True)
    student.requires_grad_(False).eval()
    for split_name, loader in (("val", val_loader), ("test", test_loader)):
        path = OUTPUT_DIR / "evaluation" / f"seed_{seed}_{variant}_{split_name}.json"
        if path.exists():
            continue
        torch.backends.cudnn.allow_tf32 = split_name == "val"
        metrics = validate(student, loader)
        losses = evaluate_loss(student, loader, DEVICE, use_amp=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "seed": seed, "variant": variant, "split": split_name, "student": STUDENT, "metrics": metrics,
            "checkpoint_metadata": {"epoch": checkpoint["epoch"], "path": str(directory / "student_best_map.pth")},
            "student_detection_loss": losses,
        }, indent=2))
        temporary.replace(path)
        print(f"seed {seed} {variant} {split_name}: mAP={metrics['map']:.4f}, AP50={metrics['map_50']:.4f}")
    torch.backends.cudnn.allow_tf32 = True



def smoke():
    global train_loader, val_loader, OUTPUT_DIR
    from torch.utils.data import Subset
    import shutil
    seed = SEEDS[0]
    root = OUTPUT_DIR
    def bounded(data, size, shuffled):
        return DataLoader(Subset(data, range(size)), batch_size=2, shuffle=shuffled,
                          generator=torch.Generator() if shuffled else None,
                          num_workers=2, collate_fn=detection_collate_fn)
    train_loader = bounded(train_data, 80, True)
    val_loader = bounded(val_data, 8, False)
    frozen = {k:v.detach().cpu().clone() for k,v in teacher.state_dict().items()}
    assert not teacher.training and all(not p.requires_grad for p in teacher.parameters())
    calls = {"encoder":0,"decoder":0}
    def count(name):
        def hook(*args):
            calls[name] += 1
        return hook
    teacher.model.encoder.register_forward_pre_hook(count("encoder"))
    teacher.model.decoder.register_forward_pre_hook(count("decoder"))
    steps=[]
    def after_step(opt,args,kwargs):
        grads=[]
        for p in (opt.param_groups[0]["params"][0],opt.param_groups[0]["params"][-1]):
            assert p.grad is not None
            grads.append(float(p.grad.abs().sum()))
        assert all(np.isfinite(v) and v>0 for v in grads)
        steps.append(grads)
    from torch.optim.optimizer import register_optimizer_step_post_hook
    guard=register_optimizer_step_post_hook(after_step)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        OUTPUT_DIR=Path(tmp)
        torch.cuda.reset_peak_memory_stats()
        train_run(seed, VARIANTS[0], 1)
        folder=run_dir(seed, VARIANTS[0])
        last=folder/"student_last.pth"
        state=torch.load(last,map_location="cpu",weights_only=False)
        best=torch.load(folder/"student_best_map.pth",map_location="cpu",weights_only=False)
        assert best["epoch"]==1 and state["history"][0]["train"]["successful_updates"]>0
        assert torch.equal(state["adapter_state_dict"]["weight"],best["adapter_state_dict"]["weight"])
        train_run(seed,VARIANTS[0],2)
        recovered=torch.load(last,map_location="cpu",weights_only=False)
        assert len(recovered["history"])==2 and recovered["history"][0]==state["history"][0]
        assert recovered["scheduler"]["optimizer_updates"]>state["scheduler"]["optimizer_updates"]
        assert not torch.equal(recovered["adapter_state_dict"]["weight"],state["adapter_state_dict"]["weight"])
        assert calls=={"encoder":80,"decoder":0}
        assert all(p.grad is None for p in teacher.parameters())
        assert all(torch.equal(v.cpu(),frozen[k]) for k,v in teacher.state_dict().items())
        h=recovered["history"][-1]["train"]
        assert all(np.isfinite(v) for v in h.values())
        peak=torch.cuda.max_memory_allocated()/2**30
        reserved=torch.cuda.max_memory_reserved()/2**30
    guard.remove()
    OUTPUT_DIR=root
    # Time steady-state training separately from Windows worker startup.
    class Timed:
        def __init__(self, loader):
            self.loader=loader
        def __len__(self):
            return len(self.loader)
        def __iter__(self):
            for i,batch in enumerate(self.loader):
                if i==8:
                    torch.cuda.synchronize()
                    self.start=time.perf_counter()
                yield batch
    timed=Timed(train_loader)
    train_loader=timed
    model=build_student().to(DEVICE)
    model.load_state_dict(recovered["model_state_dict"])
    adapter=ADAPTER().to(DEVICE)
    adapter.load_state_dict(recovered["adapter_state_dict"])
    opt=torch.optim.AdamW(list(model.parameters())+list(adapter.parameters()),lr=LR,weight_decay=WEIGHT_DECAY)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=50,eta_min=MIN_LR)
    train_epoch(model,adapter,opt,make_grad_scaler(DEVICE),sched,True)
    torch.cuda.synchronize()
    seconds=(time.perf_counter()-timed.start)/32
    result=dict(torch=str(torch.__version__),cuda=torch.version.cuda,transformers=transformers.__version__,
                os=platform.platform(),gpu=torch.cuda.get_device_name(),student_shape=[2,STUDENT_CHANNELS,20,20],
                encoder_shape=[2,TEACHER_CHANNELS,20,20],encoder_calls_two_epochs=80,decoder_calls=calls["decoder"],
                successful_gradient_checks=len(steps), resumed_epoch=2,smoke_metrics=h,
                peak_allocated_GiB=peak,peak_reserved_GiB=reserved,train_seconds_per_batch=seconds,
                train_only_hours_four_seeds=seconds*5250*200/3600)
    print(json.dumps(result,indent=2))
    (root/"smoke.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("smoke","train"))
    action=parser.parse_args().action
    assert DEVICE.type=="cuda"
    setup()
    if action=="smoke":
        smoke()
    else:
        assert (OUTPUT_DIR/"smoke.json").is_file()
        from contextlib import ExitStack
        sys.path.insert(0,str(ROOT/"scripts"))
        from ablation_queue_utils import queue_lock, keep_awake
        with queue_lock(OUTPUT_DIR/"queue.lock"),keep_awake():
            for seed in SEEDS:
                train_run(seed,VARIANTS[0])
                evaluate_run(seed,VARIANTS[0])
                from report_pkd import report
                report(OUTPUT_DIR,REFERENCE_EVAL_DIR)

