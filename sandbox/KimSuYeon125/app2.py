"""개인 Gradio 데모에서 모델 1과 모델 2 결과를 단계별로 표시한다."""

import argparse
import base64
from html import escape
from io import BytesIO
import json
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import torch
from PIL import Image, ImageOps

from train_KSY_model2 import BUILDERS, CLASSES, HERE, RUNS, LeafPhotos

MODEL1_CLASSES = ("초록잎", "초록 아님")
MODEL2_DISPLAY = ("단풍", "단풍 아님")
EXPERIMENTS = HERE / "personal_experiments"
MODEL1_RUNS = {
    "MobileNetV3-Small": EXPERIMENTS / "mobilenet/both/runs/mobilenet_v3_small_feature_seed42",
    "ResNet18": EXPERIMENTS / "both/runs/resnet18_feature_seed42",
}
MODEL2_RUNS = {
    "ResNet18": RUNS / "resnet18",
    "EfficientNet-B0": RUNS / "efficientnet_b0",
    "MobileNetV3-Small": RUNS / "mobilenet_v3_small",
}


CSS = """
.gradio-container {
    background: radial-gradient(ellipse at top left, #e1ebd9, transparent 62%), #f7f7ef !important;
    color: #172e25;
    min-height: 100vh;
}
#leaf-workspace { max-width: 1050px; margin: 0 auto; padding: 22px 12px 38px; gap: 22px; }
#leaf-header {
    background: linear-gradient(125deg, #16382d, #295844);
    border-radius: 24px;
    padding: clamp(24px, 5vw, 48px);
    color: #fff;
}
#leaf-header h1 { color: #fff; font-size: clamp(32px, 6vw, 58px); margin: 0 0 10px; letter-spacing: -.05em; }
#leaf-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 24px; }
#leaf-header .leaf-intro { flex: 1 1 245px; }
#leaf-header .leaf-gallery { display: flex; gap: 10px; margin: 0; }
#leaf-header .leaf-gallery img {
    width: clamp(96px, 13vw, 146px); height: clamp(112px, 15vw, 166px);
    object-fit: cover; border-radius: 16px; border: 2px solid #ffffff55;
}
#leaf-header .leaf-gallery figure:first-child img { transform: rotate(-4deg); }
#leaf-header .leaf-gallery figure:last-child img { transform: rotate(4deg); }
#leaf-header p { color: #dce8d8; margin: 0; line-height: 1.6; }
#leaf-panels { gap: 18px; align-items: stretch; }
.leaf-card {
    background: #fff !important;
    border: 1px solid #dbe4d8 !important;
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 6px 22px #203c2510;
}
.leaf-card h2 { color: #1c3b2e; margin: 0; font-size: 21px; }
#leaf-status p { color: #435c50; margin: 4px 0; line-height: 1.6; }
#leaf-photo { overflow: hidden; border-radius: 12px; }

#leaf-workspace { max-width: 1120px; }
#leaf-header h1 { line-height: 1.12; }
#leaf-header .leaf-gallery figure { margin: 0; }
#leaf-header .leaf-gallery figcaption { color: #f1f4e7; font-size: 13px; margin-top: 8px; text-align: center; }
#leaf-photo { border: 1px dashed #83a18f; }
.leaf-result { border-radius: 16px; padding: 22px; background: #edf4ee; color: #17372a; }
.leaf-result.warm { background: #fff2df; color: #622e19; }
.leaf-result small { display: block; font-weight: 650; margin-bottom: 6px; }
.leaf-result strong { font-size: clamp(24px, 3vw, 38px); line-height: 1.15; }
.leaf-rows { margin-top: 22px; display: grid; gap: 15px; color: #233a2f; }
.leaf-score { display: flex; justify-content: space-between; gap: 8px; font-size: 15px; }
.leaf-track { height: 10px; border-radius: 20px; overflow: hidden; background: #e7ece5; margin-top: 5px; }
.leaf-track span { display: block; height: 100%; border-radius: inherit; background: #367a54; }
.leaf-track.warm span { background: #a85028; }
.leaf-empty { min-height: 230px; display: grid; place-content: center; text-align: center; padding: 24px;
    background: #f2f6ef; color: #375344; border-radius: 16px; }
.leaf-empty span { font-size: 38px; margin-bottom: 8px; }
@media (max-width: 640px) {
    #leaf-workspace { padding-inline: 4px; }
    #leaf-header { border-radius: 18px; }
    .leaf-card { padding: 14px; }
}

.gradio-container { background: radial-gradient(ellipse at -8% 94%, #dfe7ce 0 17%, transparent 17.4%), radial-gradient(ellipse at 108% 26%, #e4ead4 0 21%, transparent 21.4%), #f7f3ea !important; }
#leaf-workspace { max-width: 1230px; }
#leaf-header { background: transparent; padding: clamp(20px, 4vw, 52px) clamp(10px, 4vw, 56px); }
#leaf-header .leaf-intro { text-align: center; }
#leaf-header h1 { color: #163623; font-weight: 850; }
#leaf-header p { color: #515a50; font-size: clamp(15px, 1.8vw, 21px); }
#leaf-header .leaf-gallery img { border: 5px solid #fffdf8; box-shadow: 0 6px 16px #4a4b302b; }
#leaf-header .leaf-gallery figure { transition: transform 220ms ease; }
#leaf-header .leaf-gallery figure:hover { transform: translateY(-4px); }
#leaf-header .leaf-gallery figcaption { display: none; }
.leaf-card { background: #fffdfa !important; border-color: #ede9dd !important; border-radius: 24px; }
#leaf-photo { border: 2px dashed #a7b09e; border-radius: 18px; transition: border-color 160ms ease; }
#leaf-photo:hover, #leaf-photo:focus-within { border-color: #547d43; }
.leaf-empty { background: #f3f1e9; min-height: 222px; }
.leaf-empty span { font-size: 48px; }
.leaf-rows { grid-template-columns: repeat(2,minmax(0,1fr)); gap: 12px; margin-top: 14px; }
.leaf-tile { padding: 14px; border-radius: 16px; background: #dce9d9; color: #243e2a; font-weight: 700; }
.leaf-tile.warm { background: #f1dbc3; color: #533420; }
.leaf-score { flex-wrap: wrap; }
.leaf-reveal { animation: leaf-reveal 230ms ease-out both; }
.leaf-reveal .leaf-track span { transform-origin: left; animation: leaf-grow 420ms ease-out both; }
@keyframes leaf-reveal { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
@keyframes leaf-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@media (max-width: 640px) { #leaf-header { justify-content: center; } }
@media (prefers-reduced-motion: reduce) {
    .leaf-reveal, .leaf-reveal .leaf-track span { animation: none; }
    #leaf-photo, #leaf-header .leaf-gallery figure { transition: none; }
}
"""
EMPTY = (
    '<div class="leaf-empty" role="status"><span aria-hidden="true">🌱</span>'
    '<strong>아직 이미지가 업로드되지 않았어요.</strong><p>사진을 올리면 여기에 분류 결과가 표시돼요.</p></div>'
    '<div class="leaf-rows"><div class="leaf-tile">🌿 초록색 잎</div>'
    '<div class="leaf-tile warm">🍂 초록색이 아닌 잎</div></div>'
)


def leaf_gallery() -> str:
    photos = []
    for filename, description in (
        ("1000038354.jpg", "짙은 초록 잎"),
        ("1000038403.jpg", "붉게 물든 잎"),
    ):
        path = next((HERE.parents[1] / "data").rglob(filename), None)
        if path is not None:
            with Image.open(path) as original:
                image = ImageOps.fit(ImageOps.exif_transpose(original).convert("RGB"), (300, 344))
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=88)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            photos.append(
                f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="{description}">'
                f'<figcaption>{description}</figcaption></figure>'
            )
    return f'<div class="leaf-gallery">{"".join(photos)}</div>' if photos else ""



def result_card(probabilities: dict[str, float], first_class: str = MODEL1_CLASSES[0]) -> str:
    winner = max(probabilities, key=probabilities.__getitem__)
    icon, tone = ("🌿", "") if winner == first_class else ("🍂", "warm")
    scores = []
    for label, probability in probabilities.items():
        percent = probability * 100
        color = "" if label == first_class else "warm"
        heading = f'<div class="leaf-score"><span>{escape(label)}</span><b>{percent:.1f}%</b></div>'
        bar = f'<div class="leaf-track {color}" aria-hidden="true"><span style="width:{percent:.2f}%"></span></div>'
        scores.append(f'<div class="leaf-tile {color}">{heading}{bar}</div>')
    return (
        f'<div class="leaf-reveal" role="status"><div class="leaf-result {tone}"><small>모델 예측</small>'
        f'<strong><span aria-hidden="true">{icon}</span> {escape(winner)}</strong></div>'
        f'<div class="leaf-rows">{"".join(scores)}</div></div>'
    )

WAITING = '<div class="leaf-result"><p>1차에서 초록 아님으로 분류되면 단풍 여부를 표시해요.</p></div>'
SKIPPED = '<div class="leaf-result"><p>초록잎으로 판정되어 1차에서 끝났어요.</p></div>'


class Predictor:
    def __init__(self, run: Path, labels: tuple[str, str]):
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        name = cfg["model"]
        builder, _ = BUILDERS[name]
        model = builder(weights=None)
        if name == "resnet18":
            model.fc = torch.nn.Linear(model.fc.in_features, 2)
        else:
            model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 2)
        model.load_state_dict(torch.load(run / "best.pth", map_location="cpu", weights_only=True))
        self.model = model.eval()
        self.labels = labels

    @torch.inference_mode()
    def __call__(self, path: str) -> dict[str, float]:
        dataset = LeafPhotos([(Path(path), 0, "")], train=False)
        image, _ = dataset[0]
        scores = self.model(image.unsqueeze(0)).softmax(dim=1)[0].tolist()
        return dict(zip(self.labels, scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()
    torch.set_num_threads(4)

    first = {name: Predictor(run, MODEL1_CLASSES) for name, run in MODEL1_RUNS.items()}
    second = {}
    val_scores = {}
    for name, run in MODEL2_RUNS.items():
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if cfg.get("task") != "model2_autumn_color" or tuple(cfg.get("label_order", ())) != CLASSES:
            raise ValueError(f"모델 2 라벨 순서를 확인할 수 없습니다: {run}")
        result = json.loads((run / "result.json").read_text(encoding="utf-8"))
        val_scores[name] = result["val_macro_f1"]
        second[name] = Predictor(run, MODEL2_DISPLAY)

    def classify(path, first_name, second_name):
        if path is None:
            return EMPTY, WAITING, ""
        green_scores = first[first_name](path)
        if max(green_scores, key=green_scores.get) == MODEL1_CLASSES[0]:
            return result_card(green_scores), SKIPPED, "**최종 판정: 초록잎**"
        autumn_scores = second[second_name](path)
        verdict = max(autumn_scores, key=autumn_scores.get)
        return result_card(green_scores), result_card(autumn_scores, MODEL2_DISPLAY[0]), f"**최종 판정: {verdict}**"

    with gr.Blocks(title="잎 색상 분류 · 2단계") as demo:
        with gr.Column(elem_id="leaf-workspace"):
            gr.HTML(
                '<header id="leaf-header"><div class="leaf-intro">'
                '<h1>잎 색상 분류 <span aria-hidden="true">🍃</span></h1>'
                '<p>잎 사진을 올려 초록잎과 단풍 여부를 확인해 보세요.</p></div>'
                f'{leaf_gallery()}</header>'
            )
            with gr.Row(elem_id="leaf-panels"):
                with gr.Column(scale=1, min_width=295, elem_classes="leaf-card"):
                    gr.Markdown("## 📷 사진 업로드")
                    gr.Markdown("잎 한 장이 선명하게 나온 사진을 올려주세요.")
                    photo = gr.Image(type="filepath", sources=["upload"], height=360,
                                     show_label=False, elem_id="leaf-photo", label="잎 사진")
                with gr.Column(scale=1, min_width=295, elem_classes="leaf-card"):
                    verdict = gr.Markdown()
                    gr.Markdown("## 🌿 1차 · 초록잎 분류")
                    first_model = gr.Radio(list(first), value=next(iter(first)), label="1차 모델")
                    first_output = gr.HTML(EMPTY)
                    gr.Markdown("## 🍁 2차 · 단풍색 분류")
                    second_model = gr.Radio(list(second), value=max(val_scores, key=val_scores.get), label="2차 모델")
                    second_output = gr.HTML(WAITING)
            gr.on(
                triggers=[photo.change, first_model.change, second_model.change],
                fn=classify, inputs=[photo, first_model, second_model],
                outputs=[first_output, second_output, verdict], api_name="classify",
            )

    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=True,
                theme=gr.themes.Soft(primary_hue="green", neutral_hue="slate"), css=CSS, footer_links=[])


if __name__ == "__main__":
    main()
