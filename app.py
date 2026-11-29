import os

import gradio as gr

from predict import load_model, solve

BASE_MODEL = os.getenv("MATH_BASE_MODEL", "Qwen/Qwen2.5-Math-1.5B-Instruct")
ADAPTER = os.getenv("MATH_ADAPTER", "artifacts/mathmodel/best_adapter")
MODEL = TOKENIZER = DEVICE = None
LOAD_ERROR = None


def get_runtime():
    global MODEL, TOKENIZER, DEVICE, LOAD_ERROR
    if MODEL is None and LOAD_ERROR is None:
        try:
            MODEL, TOKENIZER, DEVICE = load_model(BASE_MODEL, ADAPTER)
        except Exception as exc:
            LOAD_ERROR = f"{type(exc).__name__}: {exc}"
    if LOAD_ERROR:
        raise RuntimeError(LOAD_ERROR)
    return MODEL, TOKENIZER, DEVICE


def answer(problem, max_tokens):
    if not problem or not problem.strip():
        return "Please enter a mathematical problem."
    model, tokenizer, device = get_runtime()
    return solve(problem.strip(), model, tokenizer, device, int(max_tokens))


with gr.Blocks(title="AxiomForge") as demo:
    gr.Markdown("# AxiomForge\nA research prototype for Olympiad-style mathematical problem solving.")
    gr.Markdown("Generated solutions are not formally verified. Check proofs and calculations independently.")
    question = gr.Textbox(lines=7, label="Problem", placeholder="Enter a mathematical problem...")
    max_tokens = gr.Slider(128, 1536, value=768, step=64, label="Maximum generated tokens")
    submit = gr.Button("Solve", variant="primary")
    output = gr.Markdown(label="Generated solution")
    submit.click(answer, inputs=[question, max_tokens], outputs=output)
    question.submit(answer, inputs=[question, max_tokens], outputs=output)


if __name__ == "__main__":
    demo.queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
