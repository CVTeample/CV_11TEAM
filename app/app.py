"""데모 웹앱 (Gradio): 잎 사진이나 짧은 영상을 넣으면 초록잎 / 단풍 / 단풍 아님 / 애매함으로 판정한다.

- 판정은 src/cascade.py: 모델 1(초록잎인가) → 모델 2(단풍인가), 확률이 가운데쯤이면 '애매함'
- 입력 (12-06 R14): 사진 업로드·웹캠 촬영, 영상 업로드·웹캠 녹화
  영상은 프레임을 고르게 몇 장 뽑아 같은 규칙으로 판정한다(확률은 프레임 평균)
- 모델 1이 애매하면 모델 2 결과는 '참고용'으로만 보여 주고 최종 판정에 쓰지 않는다 (R12 수연 제안)
- 사진·영상을 읽지 못하면 다시 올려 달라고 안내한다 (R12 수연 제안)
- 수업 조건대로 이 컴퓨터 안에서만 열린다(127.0.0.1, 외부 공유 안 함). Gradio 사용 통계 전송은 끈다

실행 (저장소 맨 위에서): python -I app/app.py   → 브라우저에서 http://127.0.0.1:7860
필요한 학습 결과(git에 없음, 따로 받음): runs/N_effb0_finetune_direct_ep60/, runs/M2_effb0_finetune_s42/
"""

import argparse
import os
import sys
from html import escape
from pathlib import Path

# Gradio가 사용 통계를 밖으로 보내지 않게 한다 (gradio를 불러오기 전에 설정해야 함)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cascade import MODEL2_RUN, Cascade  # noqa: E402
from common import load_image, shrink  # noqa: E402
from predict import DEFAULT_RUN  # noqa: E402

N_FRAMES = 8  # [시작값] 영상에서 뽑을 프레임 수 (2초 영상이면 0.25초마다 한 장)

# 판정별 색과 설명 (화면 카드)
LOOK = {
    "초록잎": ("green", "초록 계열이 눈에 띄는 잎이에요."),
    "단풍": ("warm", "빨강·노랑·주황·갈색으로 물든 잎이에요."),
    "단풍 아님": ("dark", "넓게 짙은 변색이나 병든 잎으로 보여요."),
    "애매함": ("gray", "확신이 없어서 억지로 고르지 않았어요."),
}

CSS = """
.gradio-container { background: #f6f3ea !important; }
#wrap { max-width: 1180px; margin: 0 auto; }
#title h1 { color: #1e3a2b; font-size: 40px; margin: 8px 0 4px; }
#title p { color: #4f5a50; font-size: 17px; margin: 0; }
.card { background: #fffdf8 !important; border: 1px solid #e6e0d2 !important; border-radius: 18px !important; padding: 14px !important; }
.verdict { border-radius: 16px; padding: 22px 24px; color: #fbfaf6; }
.verdict small { display: block; font-size: 15px; opacity: .85; margin-bottom: 4px; }
.verdict strong { font-size: 38px; line-height: 1.15; color: #fbfaf6 !important; }
.verdict small, .verdict b { color: #fbfaf6 !important; }
.verdict p { margin: 8px 0 0; font-size: 16px; color: #fbfaf6; }
.verdict.green { background: #2e7148; }
.verdict.warm { background: #b9531c; }
.verdict.dark { background: #3a4a40; }
.verdict.gray { background: #6b716a; }
.verdict.error { background: #8a2c2c; }
.note { margin-top: 10px; padding: 10px 14px; border-radius: 12px; background: #fff2df; color: #5a3418; font-size: 15px; }
.empty { padding: 28px; border-radius: 16px; background: #eef1e8; color: #3d5245; text-align: center; font-size: 17px; }
"""

# 브라우저가 다크 모드여도 밝은 화면으로 연다 (발표 화면에서 카드 색이 바뀌지 않게)
FORCE_LIGHT = """() => { const u = new URL(window.location); if (u.searchParams.get('__theme') !== 'light') {
  u.searchParams.set('__theme', 'light'); window.location.replace(u); } }"""

EMPTY = '<div class="empty">사진이나 영상을 넣으면 여기에 판정이 나와요.</div>'


def verdict_html(r: dict, extra: str = "") -> str:
    """판정 결과 카드 (판정, 한 줄 설명, 이유, 참고용 안내)."""
    tone, desc = LOOK[r["판정"]]
    body = escape(r.get("이유") or desc)
    html = (f'<div class="verdict {tone}"><small>최종 판정{escape(extra)}</small>'
            f'<strong>{escape(r["판정"])}</strong><p>{body}</p></div>')
    if r["모델2_참고용"]:
        html += ('<div class="note"><b>참고용</b>: 모델 1이 초록잎인지 확실하지 않아서, 아래 모델 2 결과는 '
                 '최종 판정에 반영하지 않았어요.</div>')
    return html


def error_html(msg: str) -> str:
    return f'<div class="verdict error"><small>다시 시도해 주세요</small><strong>읽지 못했어요</strong><p>{escape(msg)}</p></div>'


def model2_label(r: dict) -> str:
    return "모델 2: 단풍인가 (참고용, 최종 판정에 안 씀)" if r["모델2_참고용"] else "모델 2: 단풍인가"


def read_frames(path: str, n: int = N_FRAMES) -> list:
    """영상에서 프레임 n장을 고르게 뽑아 PIL 사진(짧은 변 320)으로 돌려준다. 못 읽으면 빈 목록."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total > 0:
        # 맨 앞·맨 뒤 프레임은 흔들림이 많아서 조금 안쪽에서 고르게 뽑는다
        idx = [round(total * (i + 0.5) / n) for i in range(n)]
        for i in sorted(set(min(j, total - 1) for j in idx)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, bgr = cap.read()
            if ok:
                frames.append(shrink(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    else:
        # 프레임 수를 모르는 영상(웹캠 녹화 등)은 끝까지 읽은 뒤 고르게 고른다
        allf = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            allf.append(bgr)
        step = max(1, len(allf) // n)
        frames = [shrink(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))) for b in allf[step // 2::step][:n]]
    cap.release()
    return frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run1", default=DEFAULT_RUN, help="모델 1 학습 결과 이름 (runs/ 아래)")
    p.add_argument("--run2", default=MODEL2_RUN, help="모델 2 학습 결과 이름 (runs/ 아래)")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()

    cas = Cascade(a.run1, a.run2)

    def classify_photo(path):
        if path is None:
            return EMPTY, None, gr.update(value=None, label="모델 2: 단풍인가")
        try:
            r = cas.images([load_image(Path(path))])
        except Exception:  # 손상된 파일, 사진이 아닌 파일 등
            return error_html("사진을 열 수 없어요. 잎이 잘 보이는 사진(jpg·png)을 다시 올려 주세요."), None, None
        return verdict_html(r), r["모델1"], gr.update(value=r["모델2"], label=model2_label(r))

    def classify_video(path):
        if path is None:
            return EMPTY, None, gr.update(value=None, label="모델 2: 단풍인가"), None
        try:
            frames = read_frames(path)
        except Exception:
            frames = []
        if not frames:
            return error_html("영상에서 장면을 읽지 못했어요. 2초 정도 잎을 비춘 영상(mp4)을 다시 올려 주세요."), None, None, None
        r = cas.images(frames)
        # 프레임마다 따로 판정한 결과도 보여 준다 (영상 전체 판정은 프레임 평균 확률로 냄)
        gallery = [(f, cas.images([f])["판정"]) for f in frames]
        return (verdict_html(r, f" (프레임 {len(frames)}장 평균)"), r["모델1"],
                gr.update(value=r["모델2"], label=model2_label(r)), gallery)

    with gr.Blocks(title="잎 판정 데모 · 11조") as demo:
        with gr.Column(elem_id="wrap"):
            gr.HTML('<div id="title"><h1>잎 한 장으로 단풍 가려내기</h1>'
                    '<p>모델 1(초록잎인가) → 모델 2(단풍인가). 확률이 가운데쯤이면 ‘애매함’으로 답해요.</p></div>')
            with gr.Tabs():
                with gr.Tab("사진"):
                    with gr.Row():
                        with gr.Column(elem_classes="card"):
                            # filepath로 받아 직접 연다 (폰 사진 회전 정보 반영)
                            img = gr.Image(type="filepath", sources=["upload", "webcam"], label="잎 사진 (업로드 또는 웹캠)",
                                           height=380)
                            gr.Markdown("잎 한 장을 화면 가운데에 크게 찍은 사진이 가장 잘 맞아요.")
                        with gr.Column(elem_classes="card"):
                            v1 = gr.HTML(EMPTY)
                            o1 = gr.Label(num_top_classes=2, label="모델 1: 초록잎인가")
                            o2 = gr.Label(num_top_classes=2, label="모델 2: 단풍인가")
                    img.change(classify_photo, inputs=img, outputs=[v1, o1, o2], api_name="photo")
                with gr.Tab("영상"):
                    with gr.Row():
                        with gr.Column(elem_classes="card"):
                            vid = gr.Video(sources=["upload", "webcam"], label="잎 영상 (2초 안팎, 업로드 또는 웹캠 녹화)",
                                           height=380)
                            gr.Markdown(f"영상에서 장면 {N_FRAMES}장을 고르게 뽑아 판정하고, 확률은 평균을 내요.")
                        with gr.Column(elem_classes="card"):
                            v2 = gr.HTML(EMPTY)
                            p1 = gr.Label(num_top_classes=2, label="모델 1: 초록잎인가 (프레임 평균)")
                            p2 = gr.Label(num_top_classes=2, label="모델 2: 단풍인가")
                    frames = gr.Gallery(label="뽑은 장면과 장면별 판정", columns=8, height=200)
                    vid.change(classify_video, inputs=vid, outputs=[v2, p1, p2, frames], api_name="video")
            # 마크다운에서 ~는 취소선이 되므로 범위는 – 로 적는다
            gr.Markdown(f"모델 1 `{a.run1}` (애매함 범위 {cas.band1[0]}–{cas.band1[1]}) · "
                        f"모델 2 `{a.run2}` (애매함 범위 {cas.band2[0]}–{cas.band2[1]}) · 이 컴퓨터 안에서만 열림")

    # show_error: 사진이 아니거나 깨진 파일은 Gradio가 handler 전에 막는다. 그때도 화면에 오류 안내가 뜨게 한다
    demo.launch(server_name="127.0.0.1", server_port=a.port, share=False, inbrowser=False, show_error=True,
                css=CSS, theme=gr.themes.Soft(primary_hue="green"), footer_links=[], js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
