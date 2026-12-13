"""
Configuration for the whole system.

Every tunable number in this project lives here, not scattered through the
code. There are two reasons for that discipline:

  1. Reproducibility. A run is defined by (code commit + config file). When
     you write the report you can paste the exact config that produced each
     number.
  2. Honesty. Parameters like the severity weights or the risk half-life are
     modelling choices, not facts. Keeping them in one visible place makes it
     obvious how many choices the system rests on.

Load with `Config.load("configs/default.yaml")`, or just `Config()` for the
defaults that every module falls back to.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml


# ---------------------------------------------------------------------------
# Section configs
# ---------------------------------------------------------------------------


@dataclass
class DetectionConfig:
    """Video crime-detection model (the 3D-CNN)."""

    # --- Clip geometry -----------------------------------------------------
    # A 3D-CNN consumes a fixed-size block of video: (channels, frames,
    # height, width). 16 frames at 112x112 is the standard R3D-18 input and
    # keeps memory small enough to train on a single consumer GPU.
    clip_len: int = 16
    frame_size: int = 112
    # Take every Nth frame. At 30fps a stride of 4 means the 16-frame clip
    # spans ~2.1 seconds of real time, which is long enough to contain a
    # recognisable action rather than a frozen moment.
    frame_stride: int = 4

    # --- Architecture ------------------------------------------------------
    # "r3d_18"   : 3D ResNet-18, all-3D convolutions. The default.
    # "mc3_18"   : mixed 2D/3D convolutions, cheaper.
    # "r2plus1d_18": factorised (2+1)D convolutions, usually most accurate.
    backbone: str = "r3d_18"
    pretrained: bool = True  # Kinetics-400 weights. Strongly recommended.
    dropout: float = 0.5
    freeze_backbone_epochs: int = 1  # warm up the new head before unfreezing

    # --- Training ----------------------------------------------------------
    batch_size: int = 8
    epochs: int = 15
    learning_rate: float = 1e-4
    head_learning_rate: float = 1e-3  # new layers can learn faster
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    num_workers: int = 4
    seed: int = 42
    # UCF-Crime is heavily imbalanced (Normal dominates). Re-weighting the
    # loss by inverse class frequency stops the model collapsing to "Normal".
    class_balanced_loss: bool = True
    mixed_precision: bool = True

    # --- Inference ---------------------------------------------------------
    # Slide the clip window across a video with this much overlap so an event
    # straddling a window boundary is still seen intact by at least one clip.
    inference_overlap: float = 0.5
    # A clip is only emitted as a detection if the model is at least this
    # confident in a non-Normal class. Tuned on the validation set, not eyeballed.
    detection_threshold: float = 0.60
    device: str = "auto"  # "auto" | "cuda" | "cpu" | "mps"

    # --- Data --------------------------------------------------------------
    class_subset: Optional[list] = None  # e.g. the 8-class Kaggle subset
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    # Root directory of the UCF-Crime dataset on THIS machine, e.g.
    # "data/raw/UCF-Crime" or "/mnt/data/UCF_Crime". Left null by default so
    # nobody's personal path ends up committed to the repo -- set it in your
    # own copy of configs/default.yaml, or pass --data on the command line,
    # which always takes priority over this value. See README.md "Dataset
    # preparation" for the exact directory layout expected here.
    dataset_root: Optional[str] = None


@dataclass
class RandomForestConfig:
    """Random Forest baseline(s), trained on PRE-EXTRACTED features.

    This is a deliberate baseline, not a replacement for R3D-18 -- see the
    README section "Baselines: Random Forest and DBSCAN" for why comparing
    against it is worth doing. A Random Forest cannot consume raw video; it
    needs a fixed-length numeric feature vector per clip/video. Two separate
    baselines are trained, one per feature type shipped alongside UCF-Crime
    on the common Kaggle mirrors:

      "inception" : 2D CNN (Inception) features, usually per-frame, averaged
                    (or otherwise pooled) into one vector per video here.
      "c3d"       : C3D (3D CNN) features, already video/clip-level.

    Training either does not require torch or a GPU.
    """

    # Which feature set(s) to train on. Both by default, as two independent,
    # separately-reported baselines -- never averaged or concatenated,
    # because mixing them would make it impossible to say which feature type
    # is doing the work.
    feature_types: list = field(default_factory=lambda: ["inception", "c3d"])

    # Root directories for each feature type on THIS machine. Same
    # null-by-default discipline as detection.dataset_root: no personal path
    # is committed here. Set via --inception-root/--c3d-root on the CLI, or
    # in your own config file.
    inception_root: Optional[str] = None
    c3d_root: Optional[str] = None

    # If a video has per-frame features rather than one vector, pool them
    # into a single fixed-length vector this way before training.
    # "mean" : average over frames. Simple, usually a strong baseline.
    # "max"  : element-wise max over frames. Emphasises the most salient
    #          frame, which can help for short, localised anomalies.
    frame_pooling: str = "mean"

    # --- Random Forest hyperparameters (sklearn.ensemble.RandomForestClassifier) ---
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_leaf: int = 2
    # UCF-Crime is heavily imbalanced (Normal dominates) -- same problem
    # DetectionConfig.class_balanced_loss solves for R3D-18. sklearn's
    # built-in class_weight handles it here without a separate mechanism.
    class_weight: str = "balanced"
    n_jobs: int = -1
    seed: int = 42

    # Reuses detection.val_fraction / detection.test_fraction and the SAME
    # split_by_video() split as R3D-18 (via the video root, not re-derived),
    # so the two models are evaluated on identical, comparable test videos.


@dataclass
class ClusteringConfig:
    """DBSCAN, used in TWO independent, non-interchangeable roles.

    Neither role replaces anything: risk.spatial_dbscan runs ALONGSIDE the
    existing Gaussian-kernel spreading in RiskConfig (see
    risk/clustering.py::build_dbscan_risk_field) as a second, comparable
    spatial risk-mapping method -- the Gaussian approach remains the
    default/baseline used everywhere else in the system, including routing.
    detection.feature_dbscan clusters raw video FEATURE vectors for
    unsupervised grouping / anomaly flagging, independent of any label.
    """

    # --- Spatial hotspot clustering (over camera/detection locations) ------
    # Two points are "reachable" if within this many metres of each other.
    # Deliberately a separate parameter from risk.influence_sigma_m -- do not
    # assume they should match; they answer different questions (density
    # connectivity vs. smooth spatial falloff).
    spatial_eps_m: float = 200.0
    # Minimum cluster size. A single isolated risky camera with no risky
    # neighbours within spatial_eps_m becomes a DBSCAN noise point, NOT
    # discarded -- it is still routed around as a singleton "cluster of one".
    # See risk/clustering.py for why dropping noise points would be a flaw.
    spatial_min_samples: int = 2
    # How a cluster's aggregate risk is computed from its member cameras.
    # "max" : the worst camera in the cluster sets the cluster's risk.
    # "mean": average risk across member cameras.
    cluster_risk_reduction: str = "max"

    # --- Feature-space clustering (over video feature vectors) -------------
    # DBSCAN degrades in high dimensions (Inception/C3D vectors are typically
    # 2048-4096 dims) because distances concentrate -- almost every point
    # looks equally far from every other. PCA first is not optional tuning,
    # it is what makes density-based clustering meaningful here at all.
    feature_pca_components: int = 50
    feature_eps: float = 3.0  # in PCA-space units, after StandardScaler
    feature_min_samples: int = 5
    seed: int = 42


@dataclass
class RiskConfig:
    """Turning detections into a continuous risk field over space."""

    # --- Temporal decay ----------------------------------------------------
    # Crime evidence goes stale. An assault detected an hour ago should weigh
    # far more than one detected three weeks ago. Exponential decay with a
    # half-life is the standard, parameter-light way to express this.
    half_life_days: float = 7.0
    # Detections older than this are dropped entirely (keeps memory bounded).
    max_age_days: float = 90.0

    # --- Evidence to risk --------------------------------------------------
    # "saturating_rate"  : risk from the *rate* of severity-weighted crime
    #                      evidence per observed clip. Accounts for how long
    #                      each camera has been watching. Default.
    # "saturating_count" : risk from the raw accumulated evidence, ignoring
    #                      exposure. Simpler; use when cameras all observe for
    #                      comparable durations.
    mode: str = "saturating_rate"

    # How the saturation constant kappa is chosen. This is the single most
    # consequential decision in the risk model, so it is explicit.
    #
    # "auto"  : calibrate kappa from the observed spread of crime intensity
    #           across the camera network, so risk is a RELATIVE index -- a
    #           camera at `calibration_percentile` of the fleet scores ~0.63.
    #           Chosen as the default because absolute crime rates per clip
    #           are tiny (a camera processing 240 clips a day sees crime in
    #           well under 1% of them), so any hand-picked absolute kappa
    #           would either flatten every camera to ~0 or saturate them all
    #           to ~1, and the correct value would change the moment you
    #           altered the clip sampling rate. Auto-calibration removes that
    #           fragility: the units cancel.
    #
    #           Its weakness, stated plainly: a relative index cannot tell you
    #           the city is uniformly dangerous. If every camera is equally
    #           bad, they all score mid-range. It ranks places against each
    #           other, which is exactly what a router needs, but it is not an
    #           absolute measure of danger and must not be reported as one.
    #
    # "fixed" : use `kappa` verbatim. Use this once you have real deployment
    #           data and a defensible absolute threshold, or to compare two
    #           cities on the same scale.
    calibration: str = "auto"
    # Fleet percentile that maps to risk ~0.63 under auto-calibration.
    calibration_percentile: float = 0.85
    # kappa sets where the curve bends: risk = 1 - exp(-x / kappa), so x=kappa
    # gives risk 0.63. Only used when calibration == "fixed".
    kappa: float = 0.005
    kappa_count: float = 3.0
    # Guards against a camera that has seen only two clips, one of them a
    # shooting, reporting risk 1.0 on a sample size of two.
    min_exposure_clips: float = 20.0

    # --- Spatial spread ----------------------------------------------------
    # Danger does not stop at the camera's field of view. Each camera's risk
    # bleeds outward with a Gaussian kernel of this standard deviation, in
    # metres. 150m is roughly a city block.
    influence_sigma_m: float = 150.0
    # Beyond this distance a camera contributes nothing (keeps it O(1) per
    # query via a spatial cutoff rather than summing over every camera).
    influence_cutoff_m: float = 500.0

    # --- Combination and floor --------------------------------------------
    # "noisy_or"      : treat each camera as an independent chance of danger
    #                   and combine with 1 - prod(1 - r_i * k_i). Bounded,
    #                   monotone, and the right semantics for "any of these
    #                   could hurt you". Default.
    # "max"           : take the single worst nearby camera. Very interpretable.
    # "weighted_mean" : kernel-weighted average. Smoothest, but dilutes a
    #                   single severe camera among quiet neighbours.
    combine: str = "noisy_or"
    # Risk assigned to places no camera can see. NOT zero: an unobserved
    # street is unknown, not proven safe. Setting this to 0 would make the
    # router actively prefer blind spots, which is exactly backwards.
    unobserved_prior: float = 0.08


@dataclass
class UncertaintyConfig:
    """Research-gap extensions (N1-N5). All OFF by default: the legacy
    pipeline (compute_camera_risks + RiskField + plain Dijkstra) is unchanged
    unless you opt in. See UPDATES.md for the mapping to the gap analysis.
    """

    # --- N1: confusion-aware evidence -------------------------------------
    # Path to the JSON written by detection.calibration.fit_calibration. When
    # None, an identity confusion matrix is used (i.e. the classifier's
    # probabilities are trusted as-is), which is the honest fallback.
    calibration_path: Optional[str] = None
    # Dirichlet prior strength (pseudo-clips) spread over the class prior.
    prior_strength: float = 2.0
    # Additive smoothing applied to confusion-matrix counts before
    # row-normalising, so an unseen (true, pred) pair is not exactly 0.
    confusion_smoothing: float = 1.0
    # Share of 'Normal' in the DEPLOYMENT class prior pi(y). An assumption,
    # not a measurement: UCF-Crime's balance is not a street's. The value
    # 0.95 is a placeholder -- sweep it (stress test "class-prior shift").
    # None = use the calibration artefact's validation frequencies.
    prior_normal_share: Optional[float] = 0.95

    # --- N3: freshness by count discounting --------------------------------
    # Half-life used to discount Dirichlet counts (not just evidence). Old
    # evidence therefore widens the posterior instead of making a place safe.
    count_half_life_days: float = 7.0

    # --- N2 / N5: network field and scenarios -------------------------------
    # "network" = kernel of walking-graph distance (N5); "euclidean" = the
    # legacy Gaussian on straight-line distance, kept for the ablation.
    distance: str = "network"
    n_scenarios: int = 200
    # Unobserved background u_s ~ Beta(a, b). Mean a/(a+b) = 0.08 matches the
    # legacy unobserved_prior; the small a+b makes it deliberately wide.
    unobserved_beta_a: float = 0.8
    unobserved_beta_b: float = 9.2
    # True = one draw per scenario shared by all edges (correlated unknown);
    # False = independent per edge (ablation).
    shared_unobserved: bool = True
    seed: int = 0
    # How the background u_s enters an edge's scenario risk.
    #   "uniform"           : r_e,s = 1 - (1-u_s) prod_c(1 - r_c,s k)    (spec formula)
    #   "coverage_weighted" : r_e,s = 1 - (1-(1-cov_e) u_s) prod_c(...)
    # Both give r_e,s = u_s exactly on an edge no camera covers. They differ on
    # observed edges: under "uniform" the background's full variance is added
    # to every edge, so a well-watched quiet street can report a LARGER sigma
    # than a street with no camera (measured on Bengaluru: median 0.075 vs
    # 0.073). "coverage_weighted" removes the background where evidence
    # exists. Default keeps the specified formula; see README "Switching".
    background: str = "uniform"
    # An edge counts as OBSERVED when cov_e = 1 - prod_c(1 - k_ec) over cameras
    # WITH in-window evidence reaches this. 0.10 is the threshold the existing
    # explanation layer already used ("weakly observed"); with sigma = 150 m it
    # is reached within ~320 m walking distance of one camera.
    observed_coverage_threshold: float = 0.10

    # --- engine selection ---------------------------------------------------
    # "legacy"  : compute_camera_risks + Euclidean RiskField (the baseline).
    # "network" : Dirichlet posteriors + NetworkRiskField (+ incremental live
    #             updates). Used by City.risk, the API server and LiveEngine.
    engine: str = "legacy"

    # --- live incremental updates (engine = "network") ----------------------
    # Count discounting moves every camera's posterior as time passes, not only
    # cameras with new clips. Between full revaluations, unaffected cameras keep
    # the valuation time of the last revaluation; a full revaluation runs when
    # the discount accumulated since then would change counts by more than this
    # share (0.05 -> every 0.074 half-lives: 12.4 h at a 7-day half-life).
    revalue_drift_tol: float = 0.05
    # The route report marks the risk map STALE when live updates fail, a
    # stream source reports disconnected, or no update succeeded for this long
    # while the engine is supposed to be running.
    stale_after_s: float = 120.0
    # A route whose unobserved share is at least this is displayed as
    # "UNKNOWN" instead of a risk band, so a mean made mostly of the background
    # prior is never shown as a measured "low".
    unknown_route_share: float = 0.5

    # --- N4: risk-averse routing ------------------------------------------
    # cost(e) = L * (1 + lambda * (mu + kappa_sigma * sigma))
    kappa_sigma: float = 0.0
    kappa_grid: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0)
    cvar_beta: float = 0.9
    # Extra loopless alternatives (Yen) added to the candidate set.
    k_shortest: int = 4

    def __post_init__(self) -> None:
        # YAML gives lists; keep a hashable, immutable tuple.
        self.kappa_grid = tuple(float(k) for k in self.kappa_grid)
        if self.distance not in ("network", "euclidean"):
            raise ValueError("uncertainty.distance must be 'network' or 'euclidean'")
        if not 0.0 < self.cvar_beta < 1.0:
            raise ValueError("uncertainty.cvar_beta must be in (0, 1)")
        if self.background not in ("uniform", "coverage_weighted"):
            raise ValueError(
                "uncertainty.background must be 'uniform' or 'coverage_weighted'")
        if self.engine not in ("legacy", "network"):
            raise ValueError("uncertainty.engine must be 'legacy' or 'network'")
        if not 0.0 < self.observed_coverage_threshold < 1.0:
            raise ValueError("uncertainty.observed_coverage_threshold must be in (0, 1)")
        if not 0.0 < self.revalue_drift_tol < 1.0:
            raise ValueError("uncertainty.revalue_drift_tol must be in (0, 1)")
        if not 0.0 < self.unknown_route_share <= 1.0:
            raise ValueError("uncertainty.unknown_route_share must be in (0, 1]")


@dataclass
class NetworkConfig:
    """The virtual pedestrian road network."""

    # A perturbed grid: regular enough to reason about, irregular enough to
    # produce interesting routing choices.
    grid_rows: int = 12
    grid_cols: int = 12
    spacing_m: float = 120.0  # distance between adjacent intersections
    jitter_m: float = 28.0  # random displacement, makes it look like a real city
    # Fraction of grid edges deleted, creating dead ends and forcing detours.
    edge_dropout: float = 0.12
    # A few long diagonal streets, like a real city's arterial roads.
    n_diagonals: int = 8
    n_cameras: int = 22
    # Cameras cluster at high-degree intersections, as they do in reality.
    camera_placement: str = "degree_weighted"  # "degree_weighted" | "random"
    # Anchor for converting local metres to lat/lng for map display.
    origin_lat: float = 28.5450
    origin_lng: float = 77.2050
    seed: int = 7


@dataclass
class RoutingConfig:
    """Risk-aware shortest path."""

    # alpha in [0, 1) trades distance against risk.
    #   alpha = 0.0  -> pure shortest path, risk ignored
    #   alpha = 0.5  -> a maximum-risk street feels twice as long as it is
    #   alpha -> 1.0 -> minimise risk exposure almost regardless of distance
    # Internally this becomes lambda = alpha / (1 - alpha) in the edge cost
    #   cost(e) = length(e) * (1 + lambda * risk(e))
    alpha: float = 0.5
    # Hard ceiling: refuse to route through any segment riskier than this.
    # None disables the constraint. Use it to express "never send someone
    # down that alley, no matter how much time it saves".
    max_edge_risk: Optional[float] = None
    # Alphas evaluated when building the risk-vs-distance trade-off curve.
    alpha_sweep: tuple = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.85, 0.92, 0.96)
    # Walking speed, used only to report an ETA alongside the distance.
    walking_speed_mps: float = 1.35

    def __post_init__(self) -> None:
        # YAML has no tuple type, so a config loaded from disk would carry a
        # list here while an identical in-code config carried a tuple. They
        # behave the same, but `fingerprint()` would hash them differently --
        # and a fingerprint that says two identical runs differ is worse than
        # no fingerprint at all. Normalise on construction.
        self.alpha_sweep = tuple(float(a) for a in self.alpha_sweep)


@dataclass
class VizConfig:
    """Map rendering."""

    width: int = 1100
    height: int = 820
    margin: int = 60
    show_camera_labels: bool = True
    theme: str = "dark"  # "dark" | "light"


@dataclass
class PathsConfig:
    root: str = "."
    raw_data: str = "data/raw"
    processed_data: str = "data/processed"
    models: str = "outputs/models"
    figures: str = "outputs/figures"
    routes: str = "outputs/routes"
    evaluation: str = "outputs/evaluation"

    def resolve(self, key: str) -> Path:
        p = Path(self.root) / getattr(self, key)
        p.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


@dataclass
class Config:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    random_forest: RandomForestConfig = field(default_factory=RandomForestConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    viz: VizConfig = field(default_factory=VizConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)

    # -- serialisation ------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """Load from YAML. Missing keys fall back to the dataclass defaults."""
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    #: section name -> dataclass type. Explicit beats clever here.
    _SECTIONS = {
        "detection": DetectionConfig,
        "random_forest": RandomForestConfig,
        "clustering": ClusteringConfig,
        "risk": RiskConfig,
        "network": NetworkConfig,
        "routing": RoutingConfig,
        "viz": VizConfig,
        "paths": PathsConfig,
        "uncertainty": UncertaintyConfig,
    }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        unknown_sections = set(data) - set(cls._SECTIONS)
        if unknown_sections:
            raise ValueError(f"Unknown config section(s): {sorted(unknown_sections)}")

        kwargs: Dict[str, Any] = {}
        for name, section_cls in cls._SECTIONS.items():
            section = data.get(name) or {}
            if not isinstance(section, dict):
                raise TypeError(f"Config section '{name}' must be a mapping")
            valid = {sf.name for sf in fields(section_cls)}
            unknown = set(section) - valid
            if unknown:
                raise ValueError(
                    f"Unknown key(s) in config section '{name}': {sorted(unknown)}. "
                    f"Valid keys: {sorted(valid)}"
                )
            kwargs[name] = section_cls(**section)
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, default_flow_style=False)

    def fingerprint(self) -> str:
        """Short stable hash of the config, for tagging output files."""
        import hashlib

        blob = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:10]


def load_config(path: Optional[str | Path] = None) -> Config:
    """Load a config file if given, otherwise return defaults."""
    if path is None:
        return Config()
    return Config.load(path)
