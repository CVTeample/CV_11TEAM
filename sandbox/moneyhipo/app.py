"""데모 웹앱 초기 버전 (Gradio): 사진을 올리면 판정 결과와 확률을 보여 준다.

- 팀 결정(2026-11-30): 사진 업로드 → 라벨 + 확률
- 지금은 모델 1(초록잎 / 초록 아님)만 있다. 모델 2와 이어 붙이기는 모델 2가 완성된 뒤에 넣는다
- 수업 조건대로 이 컴퓨터 안에서만 열린다(127.0.0.1, 외부 공유 안 함)
- 웹앱 도구는 팀에서 아직 정하지 않았다. 바꾸게 되면 예측은 predict.py를 그대로 쓰고 이 파일만 새로 만든다

실행: python app.py                       (브라우저에서 http://127.0.0.1:7860)
      python app.py --run C_resnet18_finetune   (다른 학습 결과로)
"""

import argparse
import os

# Gradio가 사용 통계를 밖으로 보내지 않게 한다 (gradio를 불러오기 전에 설정해야 함)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from predict import DEFAULT_RUN, Predictor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=DEFAULT_RUN, help="runs/ 아래 학습 결과 이름")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()

    pred = Predictor(a.run)

    def classify(path):
        # 사진을 아직 안 올렸으면 빈 결과
        if path is None:
            return None
        return pred(path)

    with gr.Blocks(title="잎 판정 데모") as demo:
        gr.Markdown(f"## 잎 판정 데모 (초기 버전)\n사진을 올리면 초록잎인지 판정합니다. 모델: `{a.run}`")
        with gr.Row():
            # filepath로 받아 predict.py에서 직접 연다 (폰 사진 회전 정보 반영)
            img = gr.Image(type="filepath", label="사진")
            out = gr.Label(num_top_classes=2, label="판정 결과")
        img.change(classify, inputs=img, outputs=out)

    demo.launch(server_name="127.0.0.1", server_port=a.port, share=False, inbrowser=True)


if __name__ == "__main__":
    main()
