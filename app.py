from __future__ import annotations

import io
from html import escape
import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from torchvision.models import mobilenet_v3_small
from torchvision import transforms

# ---------------------------------------------------------------------
# BanglaRiceLeaf Streamlit app
# Artifact names and feature extraction are matched to the Colab notebook.
# ---------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR / "artifacts"

REQUIRED_FILES = [
    "ml_hog_lbp_hsv_svm.joblib",
    "mobilenetv3_rice.pth",
    "cnn_class_centroids.npy",
    "metadata.json",
    "metrics.json",
    "model_comparison.csv",
    "rice_leaf_verifier.joblib",
    "ood_verifier_metadata.json",
]

st.set_page_config(
    page_title="BanglaRiceLeaf AI | Model Lab",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container{max-width:1500px;padding-top:3.2rem !important;padding-bottom:3rem}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 8% 0%,rgba(21,150,107,.12),transparent 34%),radial-gradient(ellipse at 100% 8%,rgba(67,135,216,.10),transparent 30%)}
[data-testid="stSidebar"]{border-right:1px solid rgba(140,170,160,.16)}
[data-testid="stMetric"]{background:rgba(128,145,140,.075);border:1px solid rgba(150,175,165,.16);border-radius:15px;padding:15px 17px}
[data-testid="stMetricLabel"] p{color:#9fb2ae!important;font-size:.82rem!important}
.hero{padding:30px 32px;border-radius:22px;border:1px solid rgba(80,180,140,.25);background:linear-gradient(115deg,rgba(9,78,57,.96),rgba(15,43,57,.97) 68%,rgba(27,67,83,.94));box-shadow:0 16px 45px rgba(0,0,0,.16);margin-bottom:22px;position:relative;overflow:hidden}
.hero h1{margin:0 0 8px;color:#f5fbf8;font-size:clamp(2rem,4vw,3rem);letter-spacing:-.045em}.hero p{margin:0;color:#c3d8d0}.hero-kicker,.eyebrow{color:#78d9b1;text-transform:uppercase;letter-spacing:.15em;font-size:.7rem;font-weight:800;margin-bottom:8px}
.eyebrow{margin:4px 0}.section-title{font-size:1.45rem;font-weight:760;letter-spacing:-.025em;margin:0 0 5px}.section-sub{color:#9fb2ae;font-size:.9rem;margin:0 0 15px}
.model-card,.prediction-card{border:1px solid rgba(150,175,165,.20);border-radius:19px;padding:20px 21px;background:linear-gradient(145deg,rgba(34,48,47,.78),rgba(20,30,37,.9));box-shadow:0 12px 28px rgba(0,0,0,.12);height:100%}
.model-card{min-height:265px}.model-card.ml,.prediction-card.ml{border-top:3px solid #4387d8}.model-card.cnn,.prediction-card.cnn{border-top:3px solid #20b77d}
.model-tag{display:inline-block;padding:5px 9px;border-radius:999px;font-size:.67rem;font-weight:800;letter-spacing:.08em;background:rgba(255,255,255,.07);color:#c4d5d0}
.model-card h3,.prediction-card h3{font-size:1.18rem;margin:12px 0 3px;color:#f4faf7}.muted,.model-sub{color:#9fb2ae;font-size:.8rem}.big-number{font-size:2.25rem;font-weight:800;letter-spacing:-.05em;color:#f4faf7;margin:6px 0}.mini-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px;margin-top:15px}.mini{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.07);border-radius:11px;padding:10px}.mini b{display:block;font-size:1rem;color:#e9f3ef}.mini span{font-size:.7rem;color:#9fb2ae}
.prediction-card{min-height:300px}.prediction-name{font-size:1.28rem;font-weight:780;color:#f4faf7;margin:13px 0 8px}.prediction-score{font-size:2rem;font-weight:800;color:#f4faf7;letter-spacing:-.04em}.status{display:inline-block;border-radius:999px;padding:5px 9px;font-size:.7rem;font-weight:750}.accepted{color:#9be8c5;background:rgba(22,163,74,.14)}.uncertain{color:#ffd28b;background:rgba(217,119,6,.14)}
.top3-row{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid rgba(150,175,165,.10);font-size:.78rem}.compare-banner{border:1px solid rgba(70,170,125,.28);background:linear-gradient(100deg,rgba(15,110,75,.18),rgba(40,95,105,.12));padding:14px 17px;border-radius:14px;margin:14px 0}
.status-good{padding:12px 14px;border-radius:12px;background:rgba(22,163,74,.10);border:1px solid rgba(22,163,74,.25)}.status-warn{padding:12px 14px;border-radius:12px;background:rgba(217,119,6,.10);border:1px solid rgba(217,119,6,.25)}
div[data-testid="stFileUploader"]{border:1px dashed rgba(90,180,140,.42);border-radius:16px;padding:10px;background:rgba(21,150,107,.045)}
.stButton>button,.stDownloadButton>button{border-radius:11px;min-height:2.65rem;font-weight:650}hr{border-color:rgba(150,175,165,.15)!important}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading trained ML and CNN models...")
def load_artifacts(artifact_dir_string: str):
    artifact_dir = Path(artifact_dir_string)
    missing = [name for name in REQUIRED_FILES if not (artifact_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing trained artifact files:\n" + "\n".join(f"- {x}" for x in missing)
        )

    metadata = read_json(artifact_dir / "metadata.json")
    metrics = read_json(artifact_dir / "metrics.json")
    comparison = pd.read_csv(artifact_dir / "model_comparison.csv")

    ml_bundle = joblib.load(artifact_dir / "ml_hog_lbp_hsv_svm.joblib")
    if not isinstance(ml_bundle, dict) or "pipeline" not in ml_bundle:
        raise ValueError("The ML model bundle has an unexpected format.")

    class_names = metadata.get("class_names") or ml_bundle.get("class_names")
    if not class_names:
        raise ValueError("No class_names found in metadata.json.")
    class_names = list(class_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_model = mobilenet_v3_small(weights=None)
    cnn_model.classifier[-1] = nn.Linear(
        cnn_model.classifier[-1].in_features, len(class_names)
    )
    try:
        state = torch.load(
            artifact_dir / "mobilenetv3_rice.pth",
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        state = torch.load(artifact_dir / "mobilenetv3_rice.pth", map_location="cpu")
    cnn_model.load_state_dict(state, strict=True)
    cnn_model.to(device)
    cnn_model.eval()

    # Dedicated binary gate trained on rice leaves + non-rice negative images.
    verifier_bundle = joblib.load(artifact_dir / "rice_leaf_verifier.joblib")
    if not isinstance(verifier_bundle, dict) or "pipeline" not in verifier_bundle:
        raise ValueError("The rice-leaf verifier bundle has an unexpected format.")
    ood_metadata = read_json(artifact_dir / "ood_verifier_metadata.json")
    ood_threshold = float(ood_metadata.get("threshold", verifier_bundle.get("threshold", 0.5)))
    if not 0.0 <= ood_threshold <= 1.0:
        raise ValueError("OOD verifier threshold must be between 0 and 1.")
    ood_pipeline = verifier_bundle["pipeline"]
    if not hasattr(ood_pipeline, "predict_proba"):
        raise ValueError("OOD verifier must support predict_proba.")

    centroids = np.load(artifact_dir / "cnn_class_centroids.npy").astype(np.float32)
    if centroids.shape[0] != len(class_names):
        raise ValueError(
            f"Centroid count ({centroids.shape[0]}) does not match class count ({len(class_names)})."
        )

    ml_config = ml_bundle.get("feature_config", {})
    ml_margin_threshold = float(metadata.get("ml_margin_threshold", 0.0))
    cnn_conf_threshold = float(metadata.get("cnn_confidence_threshold", 0.0))
    cnn_similarity_threshold = float(metadata.get("cnn_similarity_threshold", -1.0))

    return {
        "metadata": metadata,
        "metrics": metrics,
        "comparison": comparison,
        "ml_pipeline": ml_bundle["pipeline"],
        "ml_config": ml_config,
        "cnn_model": cnn_model,
        "ood_verifier": ood_pipeline,
        "ood_metadata": ood_metadata,
        "ood_threshold": ood_threshold,
        "centroids": centroids,
        "class_names": class_names,
        "device": device,
        "ml_margin_threshold": ml_margin_threshold,
        "cnn_confidence_threshold": cnn_conf_threshold,
        "cnn_similarity_threshold": cnn_similarity_threshold,
    }


def extract_ml_features(image: Image.Image, config: dict[str, Any]) -> np.ndarray:
    image_size = tuple(config.get("image_size", [128, 128]))
    rgb_image = ImageOps.exif_transpose(image).convert("RGB").resize(
        image_size, Image.Resampling.LANCZOS
    )
    rgb = np.asarray(rgb_image, dtype=np.uint8)

    gray = rgb2gray(rgb)
    hog_vector = hog(
        gray,
        orientations=int(config.get("hog_orientations", 9)),
        pixels_per_cell=tuple(config.get("hog_pixels_per_cell", [8, 8])),
        cells_per_block=tuple(config.get("hog_cells_per_block", [2, 2])),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    gray_u8 = np.asarray(gray * 255, dtype=np.uint8)
    lbp = local_binary_pattern(
        gray_u8,
        P=int(config.get("lbp_points", 8)),
        R=float(config.get("lbp_radius", 1)),
        method="uniform",
    )
    lbp_hist, _ = np.histogram(
        lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True
    )
    lbp_hist = lbp_hist.astype(np.float32)

    hsv = rgb2hsv(rgb)
    hsv_bins = tuple(config.get("hsv_bins", [8, 4, 4]))
    hsv_hist, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=hsv_bins,
        range=((0, 1), (0, 1), (0, 1)),
        density=True,
    )
    hsv_hist = hsv_hist.astype(np.float32).ravel()
    return np.concatenate([hog_vector, lbp_hist, hsv_hist]).astype(np.float32)


@st.cache_resource
def get_eval_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def normalized_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def run_prediction(image: Image.Image, model_pack: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if width < 64 or height < 64:
        raise ValueError(
            f"Image resolution is too small ({width}×{height}). Please upload a clearer image."
        )

    # Stage 1: dedicated rice-leaf verification. No disease class is exposed before this passes.
    cnn_size = int(model_pack["metadata"].get("cnn_image_size", 160))
    tensor = get_eval_transform(cnn_size)(image).unsqueeze(0).to(model_pack["device"])
    cnn_model = model_pack["cnn_model"]
    with torch.inference_mode():
        feature_map = cnn_model.features(tensor)
        embedding = cnn_model.avgpool(feature_map).flatten(1)
        logits = cnn_model.classifier(embedding)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        embedding_np = embedding.cpu().numpy().astype(np.float32)

    verifier = model_pack["ood_verifier"]
    verifier_classes = list(verifier.classes_)
    if 1 not in verifier_classes:
        raise ValueError("OOD verifier is missing the positive Rice Leaf class (label 1).")
    positive_column = verifier_classes.index(1)
    rice_score = float(verifier.predict_proba(embedding_np)[0, positive_column])
    rice_threshold = float(model_pack["ood_threshold"])

    if rice_score < rice_threshold:
        return {
            "is_rice_leaf": False,
            "rice_score": rice_score,
            "rice_threshold": rice_threshold,
            "ml": None,
            "cnn": None,
            "agreement": False,
            "elapsed_ms": (time.perf_counter() - start) * 1000,
            "image_size": f"{width}×{height}",
        }

    # Stage 2: only verifier-accepted inputs reach the original SVM and CNN disease classifiers.
    feature = extract_ml_features(image, model_pack["ml_config"]).reshape(1, -1)
    ml_prob = model_pack["ml_pipeline"].predict_proba(feature)[0]
    ml_order = np.argsort(ml_prob)[::-1]
    ml_idx = int(ml_order[0])
    ml_margin = float(ml_prob[ml_order[0]] - ml_prob[ml_order[1]])
    ml_accepted = ml_margin >= model_pack["ml_margin_threshold"]

    cnn_order = np.argsort(probs)[::-1]
    cnn_idx = int(cnn_order[0])
    embedding_norm = normalized_rows(embedding_np)
    centroid_norm = normalized_rows(model_pack["centroids"])
    similarities = embedding_norm @ centroid_norm.T
    max_similarity = float(similarities[0].max())
    cnn_confidence = float(probs[cnn_idx])
    cnn_accepted = (
        cnn_confidence >= model_pack["cnn_confidence_threshold"]
        and max_similarity >= model_pack["cnn_similarity_threshold"]
    )

    class_names = model_pack["class_names"]
    elapsed_ms = (time.perf_counter() - start) * 1000

    return {
        "is_rice_leaf": True,
        "rice_score": rice_score,
        "rice_threshold": rice_threshold,
        "ml": {
            "prediction": class_names[ml_idx],
            "confidence": float(ml_prob[ml_idx]),
            "margin": ml_margin,
            "accepted": bool(ml_accepted),
            "top3": [
                {"class": class_names[int(i)], "confidence": float(ml_prob[int(i)])}
                for i in ml_order[:3]
            ],
            "probabilities": {class_names[i]: float(ml_prob[i]) for i in range(len(class_names))},
        },
        "cnn": {
            "prediction": class_names[cnn_idx],
            "confidence": cnn_confidence,
            "similarity": max_similarity,
            "accepted": bool(cnn_accepted),
            "top3": [
                {"class": class_names[int(i)], "confidence": float(probs[int(i)])}
                for i in cnn_order[:3]
            ],
            "probabilities": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
        },
        "agreement": class_names[ml_idx] == class_names[cnn_idx],
        "elapsed_ms": elapsed_ms,
        "image_size": f"{width}×{height}",
    }


def make_gradcam(image: Image.Image, model_pack: dict[str, Any], class_index: int):
    model = model_pack["cnn_model"]
    device = model_pack["device"]
    cnn_size = int(model_pack["metadata"].get("cnn_image_size", 160))
    tensor = get_eval_transform(cnn_size)(image.convert("RGB")).unsqueeze(0).to(device)

    activations = {}
    gradients = {}
    target_layer = model.features[-1]

    def forward_hook(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        score = logits[:, class_index].sum()
        score.backward()

        activation = activations["value"].detach()[0]
        gradient = gradients["value"].detach()[0]
        weights = gradient.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * activation).sum(dim=0))
        cam = cam.cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        cam_img = Image.fromarray(np.uint8(cam * 255)).resize(
            image.size, Image.Resampling.BILINEAR
        )
        heat = np.asarray(cam_img, dtype=np.float32) / 255.0
        base = np.asarray(image.convert("RGB"), dtype=np.float32)
        # Simple red/yellow heat overlay without requiring OpenCV.
        heat_rgb = np.stack([heat, heat * 0.25, 1.0 - heat], axis=-1) * 255
        overlay = np.clip(base * 0.58 + heat_rgb * 0.42, 0, 255).astype(np.uint8)
        return Image.fromarray(overlay)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def fmt_pct(value):
    try:
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return "N/A"


def show_model_result(title: str, result: dict[str, Any], model_name: str):
    accepted = result["accepted"]
    if accepted:
        st.markdown(
            f'<div class="status-good">✓ <b>{title}:</b> candidate accepted by the model checks</div>',
            unsafe_allow_html=True,
        )
        st.subheader(result["prediction"])
    else:
        st.markdown(
            f'<div class="status-warn">⚠ <b>{title}:</b> uncertain — do not treat this as a reliable diagnosis</div>',
            unsafe_allow_html=True,
        )
        st.subheader("Uncertain / possible unknown input")
        st.caption(f"Top candidate only: {result['prediction']}")

    st.metric("Top-class score", fmt_pct(result["confidence"]))
    if model_name == "ML":
        st.metric("Top-1 vs Top-2 margin", f"{result['margin']:.3f}")
    else:
        st.metric("Feature similarity", f"{result['similarity']:.3f}")

    top_df = pd.DataFrame(result["top3"])
    top_df["confidence"] = top_df["confidence"].map(fmt_pct)
    st.dataframe(top_df, hide_index=True, use_container_width=True)



def _safe(value): return escape(str(value if value is not None else "N/A"))
def _num(row,key):
    try:
        v=row.get(key,None)
        return None if v is None or pd.isna(v) else float(v)
    except Exception: return None
def _val(row,key,pct=True):
    v=_num(row,key)
    return "N/A" if v is None else (fmt_pct(v) if pct else f"{v:.2f}")
def _model_row(df,kind):
    if df is None or df.empty: return {}
    col=next((c for c in df.columns if str(c).lower()=="model"),None)
    if col:
        for _,r in df.iterrows():
            n=str(r.get(col,"")).lower()
            if kind=="ml" and any(x in n for x in ("svm","machine","traditional","hog")): return r
            if kind=="cnn" and any(x in n for x in ("cnn","mobilenet","deep")): return r
    return df.iloc[0 if kind=="ml" or len(df)==1 else 1]
def _perf_card(title,subtitle,row,kind):
    tag="TRADITIONAL MACHINE LEARNING" if kind=="ml" else "CONVOLUTIONAL NEURAL NETWORK"
    return f'''<div class="model-card {kind}"><span class="model-tag">{tag}</span><h3>{_safe(title)}</h3><div class="model-sub">{_safe(subtitle)}</div><div class="muted" style="margin-top:16px">HELD-OUT TEST ACCURACY</div><div class="big-number">{_val(row,'accuracy')}</div><div class="mini-grid"><div class="mini"><b>{_val(row,'precision_macro')}</b><span>Macro Precision</span></div><div class="mini"><b>{_val(row,'recall_macro')}</b><span>Macro Recall</span></div><div class="mini"><b>{_val(row,'f1_macro')}</b><span>Macro F1-score</span></div><div class="mini"><b>{_val(row,'average_prediction_ms',False)} ms</b><span>Avg. prediction time</span></div></div><div class="muted" style="margin-top:12px">Training time: {_val(row,'training_seconds',False)} seconds</div></div>'''
def _prediction_card(title,subtitle,result,kind):
    accepted=bool(result.get('accepted',False)); status="accepted" if accepted else "uncertain"
    label="ACCEPTED BY MODEL CHECKS" if accepted else "UNCERTAIN · REVIEW NEEDED"
    candidate=result.get('prediction','Unknown') if accepted else f"Possible: {result.get('prediction','Unknown')}"
    extra_label="Top-1 vs Top-2 margin" if kind=="ml" else "Embedding similarity"
    extra=result.get('margin',0) if kind=="ml" else result.get('similarity',0)
    try: extra=f"{float(extra):.3f}"
    except Exception: extra="N/A"
    top="".join(f'<div class="top3-row"><span>{_safe(x.get("class",""))}</span><b>{fmt_pct(x.get("confidence",0))}</b></div>' for x in result.get('top3',[])[:3])
    tag="TRADITIONAL ML · SVM" if kind=="ml" else "DEEP LEARNING · CNN"
    return f'''<div class="prediction-card {kind}"><span class="model-tag">{tag}</span><h3>{_safe(title)}</h3><div class="muted">{_safe(subtitle)}</div><div style="margin-top:13px"><span class="status {status}">{label}</span></div><div class="prediction-name">{_safe(candidate)}</div><div class="muted">TOP-CLASS CONFIDENCE</div><div class="prediction-score">{fmt_pct(result.get('confidence',0))}</div><div class="muted" style="margin:5px 0 12px">{extra_label}: <b>{extra}</b></div><div class="muted" style="font-weight:750">TOP 3 CANDIDATES</div>{top}</div>'''
def _heading(kicker,title,subtitle):
    st.markdown(f'<div class="eyebrow">{_safe(kicker)}</div><div class="section-title">{_safe(title)}</div><div class="section-sub">{_safe(subtitle)}</div>',unsafe_allow_html=True)


def render_dashboard(pack):
    st.markdown('<div class="hero"><div class="hero-kicker">AI-powered agricultural research prototype</div><h1>🌾 BanglaRiceLeaf AI</h1><p>Rice leaf disease classification · Traditional Machine Learning vs MobileNetV3 CNN</p></div>',unsafe_allow_html=True)
    ds=pack["metrics"].get("dataset",{}); comp=pack["comparison"].copy()
    _heading("DATASET OVERVIEW","Your dataset at a glance","Validated images used in the training and evaluation workflow.")
    cols=st.columns(4)
    for c,label,key in zip(cols,["Total valid images","Training images","Validation images","Test images"],["total_unique_images","train","validation","test"]):
        v=ds.get(key,"N/A")
        try: v=f"{int(v):,}"
        except Exception: v=str(v)
        c.metric(label,v)
    st.write(""); _heading("MODEL LEADERBOARD","ML vs CNN — side-by-side performance","Both models are evaluated on the same held-out test set.")
    ml=_model_row(comp,"ml"); cnn=_model_row(comp,"cnn")
    a,b=st.columns(2,gap="large")
    with a: st.markdown(_perf_card("SVM · HOG + LBP + HSV","Feature-engineered traditional machine learning",ml,"ml"),unsafe_allow_html=True)
    with b: st.markdown(_perf_card("MobileNetV3-Small","Convolutional neural network / deep learning",cnn,"cnn"),unsafe_allow_html=True)
    x,y=_num(ml,"accuracy"),_num(cnn,"accuracy")
    if x is not None and y is not None:
        insight="Both models have the same saved test accuracy." if x==y else (f"SVM leads by {(x-y)*100:.2f} percentage points." if x>y else f"MobileNetV3-Small leads by {(y-x)*100:.2f} percentage points.")
        st.markdown(f'<div class="compare-banner"><b>🏆 Accuracy insight</b><br>{_safe(insight)}</div>',unsafe_allow_html=True)
    chart=[c for c in ["accuracy","precision_macro","recall_macro","f1_macro"] if c in comp.columns]
    if chart and "model" in comp.columns:
        _heading("VISUAL ANALYTICS","Performance metric comparison","Higher values indicate stronger classification performance.")
        st.bar_chart(comp.set_index("model")[chart].rename(columns={"accuracy":"Accuracy","precision_macro":"Macro Precision","recall_macro":"Macro Recall","f1_macro":"Macro F1"}),height=310)
    counts=ds.get("class_distribution",{})
    if counts:
        with st.expander("Explore dataset class distribution"): st.bar_chart(pd.Series(counts,name="Images"),height=280)
    note=pack["metrics"].get("important_note","")
    if note: st.info(note)

def render_comparison(pack):
    st.markdown('<div class="hero"><div class="hero-kicker">Benchmark results</div><h1>📊 Model Performance Comparison</h1><p>Side-by-side evaluation of SVM and MobileNetV3-Small on the held-out test set.</p></div>',unsafe_allow_html=True)
    comp=pack["comparison"].copy(); ml=_model_row(comp,"ml"); cnn=_model_row(comp,"cnn")
    _heading("AT-A-GLANCE COMPARISON","Two models. Same test set.","Compare predictive quality and inference speed without switching between reports.")
    a,b=st.columns(2,gap="large")
    with a: st.markdown(_perf_card("SVM · HOG + LBP + HSV","Traditional machine learning",ml,"ml"),unsafe_allow_html=True)
    with b: st.markdown(_perf_card("MobileNetV3-Small","Convolutional neural network",cnn,"cnn"),unsafe_allow_html=True)
    if not comp.empty:
        st.write(""); _heading("DETAILED BENCHMARK","Full metric breakdown","Exact saved values from model_comparison.csv.")
        st.dataframe(comp,hide_index=True,use_container_width=True)
    chart=[c for c in ["accuracy","precision_macro","recall_macro","f1_macro"] if c in comp.columns]
    if chart and "model" in comp.columns:
        _heading("VISUAL COMPARISON","Classification metrics","Direct comparison of the key test-set metrics.")
        st.bar_chart(comp.set_index("model")[chart].rename(columns={"accuracy":"Accuracy","precision_macro":"Macro Precision","recall_macro":"Macro Recall","f1_macro":"Macro F1"}),height=330)
    models=pack["metrics"].get("models",{}); names=list(models)
    mlname=next((k for k in names if any(t in k.lower() for t in ("svm","machine","traditional","ml"))),names[0] if names else None)
    cnnname=next((k for k in names if any(t in k.lower() for t in ("cnn","mobilenet","deep"))),names[1] if len(names)>1 else None)
    st.write(""); _heading("ERROR ANALYSIS","Confusion matrices & class-level reports","Expand each model to inspect correct and incorrect predictions.")
    left_col,right_col=st.columns(2,gap="large")
    for col,name,label in [(left_col,mlname,"SVM · Machine Learning"),(right_col,cnnname,"MobileNetV3-Small · CNN")]:
        with col:
            if name is None: st.info(f"No saved evaluation details found for {label}."); continue
            result=models[name]
            with st.expander(f"View {label} analysis"):
                cm=np.asarray(result.get("confusion_matrix",[]))
                if cm.size:
                    import matplotlib.pyplot as plt
                    fig,ax=plt.subplots(figsize=(7,5)); im=ax.imshow(cm,interpolation="nearest",cmap="YlGn"); fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
                    names_cls=pack["class_names"]; ax.set(xticks=np.arange(len(names_cls)),yticks=np.arange(len(names_cls)),xticklabels=names_cls,yticklabels=names_cls,ylabel="Actual class",xlabel="Predicted class",title=label)
                    plt.setp(ax.get_xticklabels(),rotation=38,ha="right",rotation_mode="anchor")
                    threshold=cm.max()/2 if cm.size else 0
                    for i in range(cm.shape[0]):
                        for j in range(cm.shape[1]): ax.text(j,i,format(cm[i,j],"d"),ha="center",va="center",color="white" if cm[i,j]>threshold else "#172b25",fontsize=8)
                    fig.tight_layout(); st.pyplot(fig,clear_figure=True); plt.close(fig)
                report=result.get("classification_report")
                if report: st.markdown("**Classification report**"); st.dataframe(pd.DataFrame(report).T,use_container_width=True)

def render_methodology(pack):
    st.markdown('<div class="hero"><div class="hero-kicker">Research methodology</div><h1>🧪 Dataset & Methodology</h1><p>How the dataset is prepared and how both trained models make predictions.</p></div>',unsafe_allow_html=True)
    st.markdown("### Dataset"); st.write("**Dataset:** BanglaRiceLeaf — five rice-leaf categories."); st.write("**Classes:**")
    cs=st.columns(min(3,max(1,len(pack["class_names"]))))
    for i,n in enumerate(pack["class_names"]): cs[i%len(cs)].markdown(f"- {_safe(n)}")
    st.divider(); a,b=st.columns(2,gap="large")
    with a:
        st.markdown(_perf_card("SVM · HOG + LBP + HSV","Traditional machine learning",_model_row(pack["comparison"],"ml"),"ml"),unsafe_allow_html=True)
        st.markdown("#### Traditional Machine Learning")
        st.write("HOG captures shape and edge patterns, LBP summarizes local texture, and HSV histograms represent colour distribution. The combined feature vector is passed through the saved StandardScaler + PCA + RBF-SVM pipeline.")
    with b:
        st.markdown(_perf_card("MobileNetV3-Small","Convolutional neural network",_model_row(pack["comparison"],"cnn"),"cnn"),unsafe_allow_html=True)
        st.markdown("#### Convolutional Neural Network")
        st.write("MobileNetV3-Small is fine-tuned for the five rice-leaf classes. The app loads the trained state dictionary produced by the Colab notebook.")
    st.divider(); st.markdown("### Unknown / invalid image handling")
    ood = pack.get("ood_metadata", {})
    test_metrics = ood.get("test_metrics", {})
    st.success("A dedicated binary rice-leaf verifier now checks each upload before SVM and CNN disease classification.")
    st.write(f"**Verifier threshold:** {pack['ood_threshold']:.3f}")
    if test_metrics:
        st.write(f"**Held-out verifier accuracy:** {test_metrics.get('accuracy', 'N/A')} · **Non-rice false-accept rate:** {test_metrics.get('non_rice_false_accept_rate', 'N/A')}")
    st.warning("OOD rejection is still best-effort. Images unlike the training negatives may pass the gate, so continue testing with new rice and non-rice images.")
    st.caption("Research prototype only. Do not use this app as a substitute for expert agricultural diagnosis.")

def main():
    st.sidebar.markdown('<div style="padding:8px 4px 16px"><div style="font-size:2rem">🌾</div><div style="font-size:1.28rem;font-weight:800">BanglaRiceLeaf</div><div class="muted">AI Research Dashboard</div></div>',unsafe_allow_html=True)
    page=st.sidebar.radio("WORKSPACE",["Dashboard","Image Prediction","Model Comparison","Dataset & Methodology"])
    st.sidebar.divider(); st.sidebar.markdown('<div class="muted">MODEL STACK</div><div style="margin-top:8px">🛡️ Rice-leaf verifier</div><div style="margin-top:6px">🔹 SVM · HOG + LBP + HSV</div><div style="margin-top:6px">🟢 MobileNetV3-Small</div>',unsafe_allow_html=True); st.sidebar.divider()
    missing=[n for n in REQUIRED_FILES if not (ARTIFACTS_DIR/n).is_file()]
    if missing:
        st.title("🌾 BanglaRiceLeaf AI"); st.error("Trained model artifacts were not found."); st.markdown("Place these files directly inside the project's **artifacts/** folder:")
        for n in missing: st.code(f"artifacts/{n}")
        st.info("First run the BanglaRiceLeaf OOD Verifier Colab notebook. Then extract its deployment bundle into this project's root and merge the files into artifacts/."); st.stop()
    try: pack=load_artifacts(str(ARTIFACTS_DIR))
    except Exception as exc:
        st.error("Could not load the trained models."); st.exception(exc); st.info("If this mentions scikit-learn version incompatibility, use a version compatible with the Colab training environment."); st.stop()
    st.sidebar.success(f"Models loaded · {str(pack['device']).upper()}")
    if page=="Dashboard": render_dashboard(pack)
    elif page=="Image Prediction": render_prediction_page(pack)
    elif page=="Model Comparison": render_comparison(pack)
    else: render_methodology(pack)

def render_prediction_page(pack):
    st.markdown('<div class="hero"><div class="hero-kicker">Verified dual-model inference</div><h1>🖼️ Rice Leaf Image Analysis</h1><p>A dedicated input verifier runs first. Only accepted rice-leaf images are sent to SVM and MobileNetV3-Small.</p></div>',unsafe_allow_html=True)
    uploads=st.file_uploader("Choose rice leaf image(s)",type=["jpg","jpeg","png","bmp","webp"],accept_multiple_files=True,help="Upload a clear rice-leaf photo. Non-rice images should be rejected before disease classification.")
    if not uploads:
        st.info("👆 Upload a rice-leaf image to run verification and compare both models side by side.")
        return
    rows=[]
    for file in uploads:
        try:
            image=Image.open(io.BytesIO(file.getvalue()))
            image=ImageOps.exif_transpose(image).convert("RGB")
            if image.width<64 or image.height<64:
                raise ValueError(f"Image resolution is too small ({image.width}×{image.height}).")
            with st.container(border=True):
                st.markdown(f"#### 📄 {escape(file.name)}")
                imgcol,rescol=st.columns([.88,1.65],gap="large")
                with imgcol:
                    st.image(image,caption=f"{image.width} × {image.height} pixels",use_container_width=True)
                    st.caption(f"File size: {file.size/1024:.1f} KB")
                with rescol:
                    with st.spinner("Verifying image and analysing accepted rice leaves..."):
                        result=run_prediction(image,pack)
                    st.markdown(f'<div class="muted">TOTAL INFERENCE TIME · <b>{result["elapsed_ms"]:.1f} ms</b> · DEVICE · <b>{_safe(pack["device"])}</b></div>',unsafe_allow_html=True)
                    gate_col1,gate_col2=st.columns(2)
                    gate_col1.metric("Rice-leaf verification",fmt_pct(result["rice_score"]))
                    gate_col2.metric("Acceptance threshold",fmt_pct(result["rice_threshold"]))
                    if not result["is_rice_leaf"]:
                        st.markdown('<div class="status-warn" style="margin-top:12px"><b>⛔ INVALID IMAGE — NOT ACCEPTED AS A RICE LEAF</b><br>The verifier rejected this upload. SVM and CNN disease classification were not run, so no disease name is shown.</div>',unsafe_allow_html=True)
                        st.caption("This protects the five disease classes from being displayed for an input that fails the dedicated rice-leaf check.")
                        final="Invalid / non-rice image — rejected before classification"
                        rows.append({"filename":file.name,"Rice-leaf score":result["rice_score"],"Verifier threshold":result["rice_threshold"],"ML model":"SVM","ML prediction":"Not run — verifier rejected image","ML confidence":None,"ML accepted":False,"CNN model":"MobileNetV3-Small","CNN prediction":"Not run — verifier rejected image","CNN confidence":None,"CNN accepted":False,"Models agree":False,"Combined status":final,"Inference ms":result["elapsed_ms"]})
                    else:
                        st.markdown('<div class="status-good" style="margin-top:12px"><b>✓ RICE-LEAF INPUT ACCEPTED</b><br>This image passed the dedicated verifier. The two disease classifiers are now being compared.</div>',unsafe_allow_html=True)
                        mlcol,cnncol=st.columns(2,gap="medium")
                        with mlcol:
                            st.markdown(_prediction_card("Machine Learning","SVM · HOG + LBP + HSV",result["ml"],"ml"),unsafe_allow_html=True)
                        with cnncol:
                            st.markdown(_prediction_card("Deep Learning","MobileNetV3-Small · CNN",result["cnn"],"cnn"),unsafe_allow_html=True)
                        if result["agreement"] and result["ml"]["accepted"] and result["cnn"]["accepted"]:
                            msg="✓ Both models agree and both model checks accepted their predictions."; cls="status-good"; final="Accepted — models agree"
                        elif not result["ml"]["accepted"] and not result["cnn"]["accepted"]:
                            msg="⚠ Both disease models flagged this image as uncertain. Do not rely on the candidate labels."; cls="status-warn"; final="Rice leaf accepted; disease prediction uncertain"
                        elif not result["agreement"]:
                            msg="⚠ SVM and CNN predict different classes. This image needs manual review."; cls="status-warn"; final="Model disagreement — review needed"
                        else:
                            msg="One disease model accepted the image while the other did not. Treat the result cautiously."; cls="status-warn"; final="Needs review"
                        st.markdown(f'<div class="{cls}" style="margin-top:14px"><b>MODEL AGREEMENT</b><br>{_safe(msg)}</div>',unsafe_allow_html=True)
                        with st.expander("🔍 Explore CNN Grad-CAM explanation"):
                            if st.button("Generate Grad-CAM",key=f"gradcam_{file.name}_{file.size}"):
                                try:
                                    idx=pack["class_names"].index(result["cnn"]["prediction"])
                                    with st.spinner("Generating Grad-CAM heatmap..."):
                                        overlay=make_gradcam(image,pack,idx)
                                    st.image(overlay,caption="Grad-CAM heat overlay · estimated CNN attention",use_container_width=True)
                                except Exception as exc:
                                    st.warning(f"Grad-CAM could not be generated: {exc}")
                        rows.append({"filename":file.name,"Rice-leaf score":result["rice_score"],"Verifier threshold":result["rice_threshold"],"ML model":"SVM","ML prediction":result["ml"]["prediction"],"ML confidence":result["ml"]["confidence"],"ML accepted":result["ml"]["accepted"],"CNN model":"MobileNetV3-Small","CNN prediction":result["cnn"]["prediction"],"CNN confidence":result["cnn"]["confidence"],"CNN accepted":result["cnn"]["accepted"],"Models agree":result["agreement"],"Combined status":final,"Inference ms":result["elapsed_ms"]})
        except (UnidentifiedImageError,OSError,ValueError) as exc:
            st.error(f"{file.name}: image could not be processed — {exc}")
            rows.append({"filename":file.name,"Rice-leaf score":None,"Verifier threshold":None,"ML model":"SVM","ML prediction":"Invalid image","ML confidence":None,"ML accepted":False,"CNN model":"MobileNetV3-Small","CNN prediction":"Invalid image","CNN confidence":None,"CNN accepted":False,"Models agree":False,"Combined status":f"Invalid image: {exc}","Inference ms":None})
        except Exception as exc:
            st.error(f"Unexpected error while processing {file.name}: {exc}")
    if rows:
        st.write("")
        _heading("BATCH REPORT","Prediction summary","Download verification and model-comparison results for all uploaded images.")
        df=pd.DataFrame(rows)
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button("⬇️ Download prediction results (CSV)",data=df.to_csv(index=False).encode("utf-8-sig"),file_name="banglariceleaf_predictions.csv",mime="text/csv",use_container_width=True)


if __name__ == "__main__":
    main()
