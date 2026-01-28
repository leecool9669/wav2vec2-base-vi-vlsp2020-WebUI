# -*- coding: utf-8 -*-
"""Wav2Vec2 Base Vietnamese VLSP2020 WebUI 演示界面（不加载真实模型权重）。"""
import gradio as gr


def fake_load_model():
    """模拟加载模型，实际不下载权重，仅用于界面演示。"""
    return "模型状态：Wav2Vec2 Base Vietnamese VLSP2020 已就绪（演示模式，未加载真实权重）"


def fake_transcribe(audio_file, use_lm):
    """模拟语音识别转录过程。"""
    if audio_file is None:
        return "请上传音频文件（支持 16kHz 采样率的 WAV 格式）"
    
    import random
    sample_transcripts = [
        "Xin chào, đây là một ví dụ về nhận dạng giọng nói tiếng Việt.",
        "Mô hình wav2vec2 đã được huấn luyện trên dữ liệu tiếng Việt từ YouTube.",
        "Hệ thống có thể nhận dạng giọng nói với độ chính xác cao.",
        "Công nghệ nhận dạng giọng nói đang ngày càng phát triển.",
    ]
    transcript = random.choice(sample_transcripts)
    
    if use_lm:
        wer_info = "使用语言模型解码，WER: 6.53%"
    else:
        wer_info = "未使用语言模型，WER: 8.66%"
    
    return f"""转录结果：
{transcript}

{wer_info}

[演示模式] 实际使用需要加载完整模型权重。"""


def fake_compare_models():
    """模拟模型性能对比。"""
    return """模型性能对比（VLSP T1 测试集）：

Base Model:
  - 无语言模型: WER 8.66%
  - 5-gram 语言模型: WER 6.53%

Large Model:
  - 无语言模型: WER 6.90%
  - 5-gram 语言模型: WER 5.32%

[演示模式] 以上为参考数据，实际性能可能因环境而异。"""


def build_ui():
    with gr.Blocks(title="Wav2Vec2 Base Vietnamese VLSP2020 WebUI", theme=gr.themes.Soft()) as demo:
        gr.Markdown("## Wav2Vec2 Base Vietnamese VLSP2020 · 语音识别 WebUI 演示")
        gr.Markdown(
            "本界面以交互方式展示 Wav2Vec2 Base Vietnamese VLSP2020 语音识别模型的典型使用流程，"
            "包括模型加载状态监控、语音转录识别以及性能对比分析等环节。该模型基于 wav2vec2 架构，"
            "在 13,000 小时的越南语 YouTube 音频数据上预训练，并在 250 小时的 VLSP ASR 数据集上微调。"
        )

        with gr.Row():
            load_btn = gr.Button("加载模型（演示）", variant="primary", size="lg")
            status_box = gr.Textbox(label="模型状态", value="尚未加载", interactive=False)
        load_btn.click(fn=fake_load_model, outputs=status_box)

        with gr.Tabs():
            with gr.Tab("语音识别转录"):
                gr.Markdown(
                    "该功能模拟将越南语语音音频转换为文本转录结果。"
                    "支持 16kHz 采样率的音频文件，可选择是否使用语言模型进行解码优化。"
                )
                with gr.Row():
                    with gr.Column():
                        audio_input = gr.Audio(
                            label="上传音频文件",
                            type="filepath",
                            sources=["upload"]
                        )
                        use_lm = gr.Checkbox(
                            label="使用 5-gram 语言模型解码",
                            value=False,
                            info="启用后可提升识别准确率"
                        )
                        transcribe_btn = gr.Button("开始识别（演示）", variant="primary")
                    
                    with gr.Column():
                        transcript_output = gr.Textbox(
                            label="转录结果",
                            lines=10,
                            interactive=False
                        )
                
                transcribe_btn.click(
                    fn=fake_transcribe,
                    inputs=[audio_input, use_lm],
                    outputs=transcript_output
                )

            with gr.Tab("模型性能对比"):
                gr.Markdown(
                    "该功能展示 Base 和 Large 两个版本模型在 VLSP T1 测试集上的性能对比，"
                    "包括使用和不使用语言模型时的词错误率（WER）表现。"
                )
                compare_btn = gr.Button("查看性能对比", variant="primary")
                compare_output = gr.Textbox(
                    label="性能对比结果",
                    lines=10,
                    interactive=False
                )
                compare_btn.click(fn=fake_compare_models, outputs=compare_output)

            with gr.Tab("技术信息"):
                gr.Markdown("""
                ### 模型架构与技术特点
                
                **预训练数据：**
                - 13,000 小时未标注的越南语 YouTube 音频数据
                - 16kHz 采样率
                
                **微调数据：**
                - 250 小时标注的 VLSP ASR 数据集
                - 专门针对越南语语音识别任务优化
                
                **模型特点：**
                - 基于 wav2vec2 架构的自监督学习
                - 支持端到端语音识别
                - 兼容 Transformers 库
                - 支持语言模型解码优化
                """)

        gr.Markdown("---\n*说明：当前为轻量级演示界面，未实际下载与加载任何大规模模型参数。*")

    return demo


def main():
    app = build_ui()
    try:
        app.launch(server_name="0.0.0.0", server_port=7860, share=False, inbrowser=False, show_error=True)
    except Exception as e:
        print(f"启动错误: {e}")
        app.launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=False, show_error=True)


if __name__ == "__main__":
    main()
