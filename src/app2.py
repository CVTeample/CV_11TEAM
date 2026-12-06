"""데모 웹앱 (Gradio): 사진을 올리면 최종 판정(초록잎 / 단풍 / 단풍 아님 / 애매함)과 단계별 확률을 보여 준다.

- 팀 결정(2026-11-30): 사진 업로드 → 라벨 + 확률
- 판정은 cascade.py (모델 1 → 모델 2, 애매함 범위 포함). 모델 2는 지금 임시 모델이다(cascade.py 참고)
- 수업 조건대로 이 컴퓨터 안에서만 열린다(127.0.0.1, 외부 공유 안 함)
- 웹앱 도구를 바꾸게 되면 판정은 cascade.py를 그대로 쓰고 이 파일만 새로 만든다

실행: python -I src/app.py         (브라우저에서 http://127.0.0.1:7860)
      python -I src/app.py --run2 <모델 2 실행 이름>
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

# Gradio가 사용 통계를 밖으로 보내지 않게 한다 (gradio를 불러오기 전에 설정해야 함)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import cv2  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade import MODEL2_RUN, Cascade  # noqa: E402
from predict import DEFAULT_RUN  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run1", default=DEFAULT_RUN, help="모델 1 학습 결과 이름 (runs/ 아래)")
    p.add_argument("--run2", default=MODEL2_RUN, help="모델 2 학습 결과 이름 (runs/ 아래)")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()

    cas = Cascade(a.run1, a.run2)

    def classify(path):
        # 사진을 아직 안 올렸으면 빈 결과
        if path is None:
            return "", None, None
        r = cas(path)
        text = f"## 판정: {r['판정']}"
        if r.get("이유"):
            text += f"\n{r['이유']}"
        if r["모델2"] is None:
            text += "\n(초록잎이라 모델 2는 돌리지 않음)"
        return text, r["모델1"], r["모델2"]

    def classify_webcam(frame):
        if frame is None:
            return "**웹캠 프레임을 받지 못했습니다.** 카메라를 다시 시작한 뒤 재시도해 주세요.", None, None
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:
                temp_path = temp.name
            Image.fromarray(frame).convert("RGB").save(temp_path, format="JPEG", quality=88)
            return classify(temp_path)
        except Exception as exc:
            return f"**웹캠 분석에 실패했습니다.** 다시 시도해 주세요.\\n\\n`{exc}`", None, None
        finally:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)

    def classify_video(video_path):
        if not video_path:
            return "**짧은 영상을 업로드해 주세요.**", None, None
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return "**영상 파일을 열 수 없습니다.** 다시 업로드해 주세요.", None, None
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = sorted(set([0, max(0, total // 4), max(0, total // 2), max(0, 3 * total // 4)]))
        paths, result = [], None
        try:
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    continue
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:
                    path = temp.name
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(path, format="JPEG", quality=88)
                paths.append(path)
                result = classify(path)
            if result is None:
                return "**영상에서 프레임을 읽지 못했습니다.** 다른 영상을 업로드해 주세요.", None, None
            return result[0] + f"\\n\\n(영상 {len(paths)}개 프레임 분석)", result[1], result[2]
        except Exception as exc:
            return f"**영상 분석에 실패했습니다.** 다시 업로드해 주세요.\\n\\n`{exc}`", None, None
        finally:
            capture.release()
            for path in paths:
                Path(path).unlink(missing_ok=True)

    css = """
    .gradio-container { background: #f5f7ef !important; }
    .gradio-container h1, .gradio-container h2, .gradio-container h3 { color: #1b4632; }
    """
    with gr.Blocks(title="잎 판정 데모", css=css) as demo:
        gr.Markdown("## 잎 판정 데모\n사진을 올리면 초록잎 / 단풍 / 단풍 아님 / 애매함으로 판정합니다.\n"
                    f"모델 1 `{a.run1}` (애매함 범위 {cas.band1[0]}~{cas.band1[1]}), "
                    f"모델 2 `{a.run2}` (애매함 범위 {cas.band2[0]}~{cas.band2[1]})")
        with gr.Row():
            # filepath로 받아 직접 연다 (폰 사진 회전 정보 반영)
            img = gr.Image(type="filepath", label="사진")
            with gr.Column():
                verdict = gr.Markdown()
                out1 = gr.Label(num_top_classes=2, label="모델 1: 초록잎인가")
                out2 = gr.Label(num_top_classes=2, label="모델 2: 단풍인가")
        img.change(classify, inputs=img, outputs=[verdict, out1, out2])
        gr.Markdown("### 🎞️ 짧은 영상 업로드\n휴대폰으로 촬영한 2초 안팎의 영상을 업로드하면 4개 프레임을 분석합니다.")
        video = gr.Video(sources=["upload"], label="영상 파일")
        video_button = gr.Button("영상 프레임 판정", variant="primary")
        video_button.click(classify_video, inputs=video, outputs=[verdict, out1, out2])
        gr.Markdown("### 📹 웹캠 입력\n카메라 사용을 허용한 뒤 잎을 비추고 현재 프레임을 판정하세요.")
        webcam = gr.Image(type="numpy", sources=["webcam"], streaming=True, label="웹캠")
        webcam_button = gr.Button("현재 프레임 판정")
        webcam_button.click(classify_webcam, inputs=webcam, outputs=[verdict, out1, out2])

    demo.launch(server_name="127.0.0.1", server_port=a.port, share=False, inbrowser=False)


if __name__ == "__main__":
    main()
