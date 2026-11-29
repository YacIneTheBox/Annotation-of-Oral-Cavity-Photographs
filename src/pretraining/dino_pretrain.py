import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class MultiCropAugmentation:
    """Turn one photo into 2 global crops (224 px) and N local crops (96 px)."""

    def __init__(self, n_local=6, global_scale=(0.4, 1.0), local_scale=(0.05, 0.4)):
        flip_and_mild_colour = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            # Mild: brightness/contrast change lighting, small saturation change,
            # NO hue change, because lesion colour carries the diagnosis.
            transforms.RandomApply([transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.1, hue=0.0)], p=0.8),
        ])
        normalise = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        def blur(p):
            return transforms.RandomApply([transforms.GaussianBlur(23, sigma=(0.1, 2.0))], p=p)

        self.global_1 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=global_scale, interpolation=transforms.InterpolationMode.BICUBIC),
            flip_and_mild_colour, blur(1.0), normalise])
        self.global_2 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=global_scale, interpolation=transforms.InterpolationMode.BICUBIC),
            flip_and_mild_colour, blur(0.1), normalise])
        self.local = transforms.Compose([
            transforms.RandomResizedCrop(96, scale=local_scale, interpolation=transforms.InterpolationMode.BICUBIC),
            flip_and_mild_colour, blur(0.5), normalise])
        self.n_local = n_local

    def __call__(self, image):
        crops = [self.global_1(image), self.global_2(image)]
        crops += [self.local(image) for _ in range(self.n_local)]
        return crops


class PhotoFolder(Dataset):
    """All photos found (recursively) in a folder. No labels."""

    def __init__(self, root, augmentation, max_images=None, seed=0):
        self.files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.files:
            raise SystemExit(f"No photo found in {root}")
        if max_images:
            random.Random(seed).shuffle(self.files)
            self.files = self.files[:max_images]
        self.augmentation = augmentation

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return self.augmentation(image.convert("RGB"))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_backbone(pretrained=True):
    """ViT-S/16 with DINO ImageNet weights. dynamic_img_size lets it accept 96 px crops."""
    import timm
    return timm.create_model("vit_small_patch16_224.dino", pretrained=pretrained,
                             num_classes=0, dynamic_img_size=True)


class DINOHead(nn.Module):
    """Projection head: MLP -> L2 normalisation -> weight-normalised last layer."""

    def __init__(self, in_dim, out_dim, hidden_dim=2048, bottleneck_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.parametrizations.weight.original0.data.fill_(1)
        self.last_layer.parametrizations.weight.original0.requires_grad = False

    def forward(self, x):
        x = self.mlp(x)
        x = F.normalize(x, dim=-1)
        return self.last_layer(x)


class MultiCropWrapper(nn.Module):
    """Run the backbone on crops of the same size together, then the head on all."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, crops):
        if not isinstance(crops, list):
            crops = [crops]
        sizes = torch.tensor([c.shape[-1] for c in crops])
        ends = torch.cumsum(torch.unique_consecutive(sizes, return_counts=True)[1], 0)
        outputs, start = [], 0
        for end in ends.tolist():
            outputs.append(self.backbone(torch.cat(crops[start:end])))
            start = end
        return self.head(torch.cat(outputs))


class DINOLoss(nn.Module):
    """Cross-entropy between the sharpened, centred teacher output and the student output."""

    def __init__(self, out_dim, n_crops, teacher_temp, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.n_crops, self.teacher_temp = n_crops, teacher_temp
        self.student_temp, self.center_momentum = student_temp, center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_out, teacher_out):
        student_chunks = (student_out / self.student_temp).chunk(self.n_crops)
        teacher_probs = F.softmax((teacher_out - self.center) / self.teacher_temp, dim=-1).detach().chunk(2)
        total, terms = 0.0, 0
        for t_index, t in enumerate(teacher_probs):
            for s_index, s in enumerate(student_chunks):
                if s_index == t_index:
                    continue  # same view: skip
                total += torch.sum(-t * F.log_softmax(s, dim=-1), dim=-1).mean()
                terms += 1
        self.update_center(teacher_out)
        return total / terms

    @torch.no_grad()
    def update_center(self, teacher_out):
        batch_center = teacher_out.mean(dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)


def cosine_schedule(start, end, epochs, steps_per_epoch, warmup_epochs=0, warmup_start=0.0):
    """One value per training step: linear warm-up, then cosine from start to end."""
    warmup_steps = int(warmup_epochs * steps_per_epoch)
    warmup = np.linspace(warmup_start, start, warmup_steps) if warmup_steps else np.array([])
    steps = np.arange(epochs * steps_per_epoch - warmup_steps)
    cosine = end + 0.5 * (start - end) * (1 + np.cos(np.pi * steps / max(len(steps), 1)))
    return np.concatenate([warmup, cosine])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with the Set 1 photos (searched recursively)")
    parser.add_argument("--out", default="dino_run")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="peak learning rate (low, because we continue from pretrained weights)")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=0.04)
    parser.add_argument("--weight-decay-end", type=float, default=0.4)
    parser.add_argument("--momentum-teacher", type=float, default=0.996)
    parser.add_argument("--teacher-temp", type=float, default=0.04)
    parser.add_argument("--out-dim", type=int, default=65536)
    parser.add_argument("--n-local", type=int, default=6, help="number of small crops per photo")
    parser.add_argument("--freeze-last-layer-epochs", type=int, default=1)
    parser.add_argument("--clip-grad", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=None, help="use fewer photos (quick test)")
    parser.add_argument("--resume", default=None, help="checkpoint.pth to continue an interrupted run")
    parser.add_argument("--no-pretrained", action="store_true", help="random start (tests only)")
    parser.add_argument("--save-every", type=int, default=10,
                        help="also keep a copy of the encoder every N epochs (encoder_epoch10.pth...)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else
                                 "  WARNING: no GPU, training will be very slow"))

    # Data
    dataset = PhotoFolder(args.data, MultiCropAugmentation(n_local=args.n_local), args.max_images, args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=(device == "cuda"), drop_last=True, persistent_workers=args.workers > 0)
    if len(loader) == 0:
        raise SystemExit("Not enough photos for one batch: lower --batch-size.")
    print(f"Photos: {len(dataset)} | batches per epoch: {len(loader)}")

    # Models: student and teacher start identical (same pretrained backbone, same head)
    student_backbone = build_backbone(not args.no_pretrained)
    teacher_backbone = build_backbone(not args.no_pretrained)
    teacher_backbone.load_state_dict(student_backbone.state_dict())
    embed_dim = student_backbone.num_features
    student = MultiCropWrapper(student_backbone, DINOHead(embed_dim, args.out_dim)).to(device)
    teacher = MultiCropWrapper(teacher_backbone, DINOHead(embed_dim, args.out_dim)).to(device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False

    criterion = DINOLoss(args.out_dim, 2 + args.n_local, args.teacher_temp).to(device)

    # Optimiser: no weight decay on biases and norm layers
    decay, no_decay = [], []
    for name, p in student.named_parameters():
        if p.requires_grad:
            (no_decay if name.endswith(".bias") or p.ndim == 1 else decay).append(p)
    optimizer = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}])
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    steps = len(loader)
    lr_schedule = cosine_schedule(args.lr, args.min_lr, args.epochs, steps, args.warmup_epochs)
    wd_schedule = cosine_schedule(args.weight_decay, args.weight_decay_end, args.epochs, steps)
    momentum_schedule = cosine_schedule(args.momentum_teacher, 1.0, args.epochs, steps)

    start_epoch, history = 0, []
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        student.load_state_dict(state["student"])
        teacher.load_state_dict(state["teacher"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        criterion.center = state["center"].to(device)
        start_epoch, history = state["epoch"] + 1, state["history"]
        print(f"Resumed from {args.resume}: starting at epoch {start_epoch + 1}")

    for epoch in range(start_epoch, args.epochs):
        student.train()
        started, losses = time.time(), []
        for i, crops in enumerate(loader):
            step = epoch * steps + i
            for g_index, group in enumerate(optimizer.param_groups):
                group["lr"] = lr_schedule[step]
                if g_index == 0:
                    group["weight_decay"] = wd_schedule[step]
            crops = [c.to(device, non_blocking=True) for c in crops]

            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                teacher_out = teacher(crops[:2])   # teacher: the 2 global crops only
                student_out = student(crops)       # student: all crops
                loss = criterion(student_out.float(), teacher_out.float())
            if not math.isfinite(loss.item()):
                raise SystemExit(f"Loss is {loss.item()}, stopping. Try a lower --lr.")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(student.parameters(), args.clip_grad)
            if epoch < args.freeze_last_layer_epochs:
                for p in student.head.last_layer.parameters():
                    p.grad = None
            scaler.step(optimizer)
            scaler.update()

            # Teacher = slow moving average of the student
            with torch.no_grad():
                m = momentum_schedule[step]
                for ps, pt in zip(student.parameters(), teacher.parameters()):
                    pt.data.mul_(m).add_((1 - m) * ps.detach().data)

            losses.append(loss.item())
            if i % 20 == 0:
                print(f"  epoch {epoch + 1}/{args.epochs}  batch {i}/{steps}  loss {loss.item():.4f}")

        mean_loss = float(np.mean(losses))
        minutes = (time.time() - started) / 60
        history.append({"epoch": epoch + 1, "loss": mean_loss, "minutes": round(minutes, 2),
                        "lr": float(lr_schedule[(epoch + 1) * steps - 1])})
        left = minutes * (args.epochs - epoch - 1)
        print(f"Epoch {epoch + 1}/{args.epochs} done | mean loss {mean_loss:.4f} | "
              f"{minutes:.1f} min | about {left:.0f} min left")

        # Save after every epoch, so nothing is lost if the session stops
        torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(),
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "center": criterion.center, "epoch": epoch, "history": history,
                    "args": vars(args)}, out / "checkpoint.pth")
        torch.save(teacher.backbone.state_dict(), out / "encoder.pth")
        if args.save_every and (epoch + 1) % args.save_every == 0:
            # Snapshots let Student B pick the best epoch with a real evaluation
            torch.save(teacher.backbone.state_dict(), out / f"encoder_epoch{epoch + 1}.pth")
        with open(out / "loss_history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

    print(f"\nFinished. Give {out / 'encoder.pth'} to Student B.")
    print("Load it with: timm.create_model('vit_small_patch16_224', num_classes=0, dynamic_img_size=True)"
          ".load_state_dict(torch.load('encoder.pth'))")


if __name__ == "__main__":
    main()
