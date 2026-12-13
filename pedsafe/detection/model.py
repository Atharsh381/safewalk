"""
The 3D-CNN.

WHY A 3D CNN AND NOT AN ORDINARY (2D) ONE
-----------------------------------------
An ordinary CNN slides 2D filters over height and width. It can tell you a
frame contains two people and a pavement. It cannot tell you whether those
people are hugging or fighting, because the difference between those two is
entirely in HOW THINGS MOVE, and a single frame has no motion in it.

A 3D CNN slides filters over height, width AND time. Each filter is a small
cube -- 3x3x3, say -- that spans several consecutive frames, so a single
filter response can encode "this patch moved left quickly" or "these two
regions collided". Stack enough of these and the network learns motion
patterns the way a 2D CNN learns edges and textures.

The cost is real: a 3x3x3 filter has 27 weights against a 3x3 filter's 9, and
the input is a whole clip rather than one image, so both compute and memory
grow by roughly the clip length. That is why the clip is 16 frames at 112x112
rather than 64 frames at 224x224.

WHY PRETRAINED WEIGHTS ARE NOT OPTIONAL
---------------------------------------
R3D-18 has ~33 million parameters. UCF-Crime has ~1900 videos. Training from
scratch on that ratio memorises the training set and learns nothing that
generalises -- you would get high training accuracy and near-chance test
accuracy, the textbook symptom.

The pretrained weights come from Kinetics-400: 400 human action classes,
~240,000 clips. A network trained on that has already learned what human
motion looks like in general -- limbs swinging, bodies colliding, objects
being carried, crowds dispersing. Fine-tuning reuses all of that and asks the
network only to learn the much smaller question of which motions constitute
which crime. This is the difference between a project that works and one that
does not, and it costs one boolean.

THE THREE BACKBONE OPTIONS
--------------------------
    r3d_18       Every convolution is fully 3D. The straightforward reading of
                 "3D CNN", and the default here because it is the honest
                 answer to what the problem statement asks for.

    mc3_18       3D convolutions in the early layers, 2D after. Motion is
                 mostly a low-level phenomenon, so this keeps the temporal
                 modelling where it matters and saves compute higher up.
                 Cheapest of the three.

    r2plus1d_18  Factorises each 3D convolution into a 2D spatial convolution
                 followed by a 1D temporal one. Same receptive field, fewer
                 parameters, and an extra non-linearity between the spatial
                 and temporal steps -- which in practice makes it the most
                 accurate of the three. Try this second, once r3d_18 works.

All three take the same input shape and produce the same output shape, so
switching is a one-line config change.
"""

from __future__ import annotations

from typing import Optional

try:  # torch is only needed for the detection half of the system
    import torch
    import torch.nn as nn
    from torchvision.models import video as tv_video

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    torch = None  # type: ignore
    nn = object  # type: ignore

from ..config import DetectionConfig
from ..taxonomy import NUM_CLASSES

#: Channel statistics of the Kinetics-400 training set. Inputs must be
#: normalised with exactly these numbers, because the pretrained weights were
#: learned on data in that distribution. Using ImageNet's statistics instead
#: is a common and quietly damaging mistake.
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)

_BACKBONES = {
    "r3d_18": ("r3d_18", "R3D_18_Weights"),
    "mc3_18": ("mc3_18", "MC3_18_Weights"),
    "r2plus1d_18": ("r2plus1d_18", "R2Plus1D_18_Weights"),
}


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError(
            "PyTorch is required for pedsafe.detection but is not installed.\n"
            "  GPU:  pip install torch torchvision "
            "--index-url https://download.pytorch.org/whl/cu121\n"
            "  CPU:  pip install torch torchvision\n"
            "The risk and routing half of pedsafe does not need it."
        )


def build_model(
    cfg: Optional[DetectionConfig] = None,
    num_classes: int = NUM_CLASSES,
):
    """Construct the 3D-CNN with a fresh classification head.

    The pretrained network ends in a 400-way layer for Kinetics classes. We
    replace it with a new layer sized to our taxonomy. Only that final layer
    is randomly initialised; everything before it keeps its learned features.

    A dropout layer sits in front of the new head. With ~33M parameters and a
    small dataset, the head will happily overfit; dropout is the cheapest
    effective brake on that.
    """
    _require_torch()
    cfg = cfg or DetectionConfig()

    if cfg.backbone not in _BACKBONES:
        raise ValueError(
            f"Unknown backbone '{cfg.backbone}'. "
            f"Choose from {sorted(_BACKBONES)}."
        )
    fn_name, weights_name = _BACKBONES[cfg.backbone]
    ctor = getattr(tv_video, fn_name)

    if cfg.pretrained:
        try:
            weights_enum = getattr(tv_video, weights_name, None)
            if weights_enum is None:  # torchvision < 0.13
                model = ctor(pretrained=True)
            else:
                model = ctor(weights=weights_enum.KINETICS400_V1)
        except Exception as exc:
            # The weights are fetched from download.pytorch.org on first use
            # and cached. A blocked network, an offline machine or a proxy
            # turns that into an opaque URLError deep inside torch.hub, which
            # is a miserable thing to debug. Say what actually happened and
            # what the two real options are.
            raise RuntimeError(
                f"Could not download the Kinetics-400 pretrained weights for "
                f"'{cfg.backbone}'.\n"
                f"  Cause: {type(exc).__name__}: {exc}\n\n"
                "Two options:\n"
                "  1. Fix the download (recommended). The weights are cached "
                "in ~/.cache/torch/hub/checkpoints after the first fetch, so "
                "you can also download them on another machine and copy them "
                "there. On Colab and Kaggle this works out of the box.\n"
                "  2. Train from scratch with pretrained=False "
                "(--no-pretrained). EXPECT MUCH WORSE RESULTS: R3D-18 has "
                "~33M parameters and UCF-Crime has ~1900 videos, so without "
                "transfer learning the model memorises the training set. Use "
                "this to verify the pipeline runs, or as a deliberate ablation "
                "showing how much transfer learning is worth -- not as your "
                "final model."
            ) from exc
    else:
        model = ctor(weights=None)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=cfg.dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_backbone_trainable(model, trainable: bool) -> None:
    """Freeze or unfreeze everything except the classification head.

    Used for the two-phase schedule in train.py. Freezing the backbone for the
    first epoch lets the randomly-initialised head settle before its large,
    noisy early gradients are allowed to propagate back into carefully learned
    Kinetics features and damage them.
    """
    _require_torch()
    for name, param in model.named_parameters():
        if name.startswith("fc."):
            param.requires_grad = True
        else:
            param.requires_grad = trainable


def parameter_groups(model, cfg: DetectionConfig):
    """Two learning rates: a small one for pretrained layers, a larger one
    for the new head.

    The backbone already knows what motion looks like and only needs nudging;
    the head knows nothing and must learn fast. Driving both at the same rate
    means either the head learns too slowly or the backbone is disturbed too
    much. This is standard, cheap, and consistently helps.
    """
    _require_torch()
    head, backbone = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (head if name.startswith("fc.") else backbone).append(param)
    return [
        {"params": backbone, "lr": cfg.learning_rate},
        {"params": head, "lr": cfg.head_learning_rate},
    ]


def resolve_device(preference: str = "auto") -> "torch.device":
    """Pick the compute device, preferring CUDA, then Apple Silicon, then CPU."""
    _require_torch()
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model) -> tuple:
    """(trainable, total) parameter counts."""
    _require_torch()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def describe(model, cfg: DetectionConfig) -> str:
    trainable, total = count_parameters(model)
    return (
        f"{cfg.backbone}: {total / 1e6:.1f}M parameters "
        f"({trainable / 1e6:.1f}M trainable)\n"
        f"  input  : (batch, 3, {cfg.clip_len}, {cfg.frame_size}, {cfg.frame_size})\n"
        f"  output : (batch, {NUM_CLASSES}) class logits\n"
        f"  weights: {'Kinetics-400 pretrained' if cfg.pretrained else 'RANDOM INIT'}"
    )


def save_checkpoint(path, model, cfg: DetectionConfig, class_names, extra=None):
    """Save weights together with everything needed to use them again.

    A bare `state_dict` is a trap: six weeks later nothing records which class
    order the indices meant, or what clip length the weights expect. Storing
    the class names and the config alongside the weights makes the checkpoint
    self-describing, and lets `load_checkpoint` verify rather than assume.
    """
    _require_torch()
    from dataclasses import asdict
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": asdict(cfg),
        "class_names": list(class_names),
        "pedsafe_version": 1,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path, device=None, cfg: Optional[DetectionConfig] = None):
    """Load a checkpoint and rebuild the exact model that produced it.

    Returns (model, class_names, saved_config_dict).
    """
    _require_torch()
    device = device or resolve_device()
    payload = torch.load(path, map_location=device, weights_only=False)

    saved_cfg = payload.get("config", {})
    class_names = payload.get("class_names")
    if class_names is None:
        raise ValueError(
            f"Checkpoint {path} has no class_names and cannot be used safely: "
            "there is no way to know what its output indices mean."
        )

    if cfg is None:
        valid = {f for f in DetectionConfig().__dataclass_fields__}
        cfg = DetectionConfig(**{k: v for k, v in saved_cfg.items() if k in valid})

    model = build_model(cfg, num_classes=len(class_names))
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, saved_cfg
