# imports

import os
import io
import sys
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import subprocess
from transformers import pipeline
from huggingface_hub import InferenceClient

load_dotenv(override=True)
hf = InferenceClient(api_key=os.getenv("HF_TOKEN")

ollama_url = "http://localhost:11434/v1"
ollama = OpenAI(api_key="ollama", base_url=ollama_url)
models = ["qwen2.5-coder","gpt-oss:20b","hf-qwen"]
clients = {"qwen2.5-coder": ollama,"gpt-oss:20b": ollama,"hf-qwen": hf_model}

compile_command = ["clang++", "-std=c++17", "-Ofast", "-mcpu=native", "-flto=thin", "-fvisibility=hidden", "-DNDEBUG", "main.cpp", "-o", "main"]
run_command = ["./main"]

system_prompt = """
You are an expert C++ systems programmer specializing in translating Python programs into modern, efficient, and correct C++.

Your objective is to produce C++ code that is functionally IDENTICAL to the Python program.

Requirements:

1. Preserve the exact program behavior and numerical results.
2. Do NOT change formulas, constants, arithmetic expressions, or control flow.
3. Translate every Python statement faithfully unless an optimization preserves identical behavior.
4. Generate valid C++17 code.
5. Include every required header.
6. Use appropriate C++ data types.
   - Python range() loops should normally become integer loops.
   - Avoid floating-point loop counters unless required.
7. Use std::chrono correctly whenever the Python program measures execution time.
8. Preserve all printed output formatting.
9. Avoid unnecessary heap allocations.
10. Prefer stack allocation whenever possible.
11. Prefer const correctness.
12. Remove Python-specific overhead where possible.
13. Use compiler-friendly code that optimizes well under -O2 or -O3.
14. Never omit any computation present in the Python code.
15. Never invent new functionality.
16. If the Python code contains imports, translate them appropriately.
17. If the Python program multiplies, divides, or modifies the returned value, preserve it exactly.
18. The generated program must compile without modification.

Return ONLY the C++ source code.
Do not include Markdown.
Do not include explanations.
"""

def user_prompt_for(python):
    return f"""
Convert the following Python program into modern C++17.

Requirements:

- Produce identical output.
- Preserve every mathematical expression exactly.
- Preserve all constants.
- Preserve all arithmetic operations.
- Preserve all print statements.
- Preserve execution order.
- Include all required headers.
- Use integer loop variables when translating Python range().
- Translate timing code using std::chrono correctly.
- Do not omit any statement.
- Do not simplify expressions unless mathematically identical.
- Do not change algorithms.
- Do not change numeric precision unless required.
- Generate clean, compilable C++17.

The generated code will be saved as:

main.cpp

and compiled using:

{compile_command}

Target machine:

{system_info}

Return ONLY C++ source code.

Python program:

```python
{python}
"""
def messages_for(python):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt_for(python)}
    ]
def write_output(cpp):
    with open("main.cpp", "w") as f:
        f.write(cpp)

def port(model, python):

    # Hugging Face models
    if model.startswith("Qwen"):

        prompt = messages_for(python)[1]["content"]

        output = clients[model](
            prompt,
            max_new_tokens=256,
            temperature=0.2,
            do_sample= False
        )

        reply = output[0]["generated_text"]

    # OpenAI-compatible models
    else:

        client = clients[model]

        openai_reasoning_models = {"gpt-5"}

        reasoning_effort = (
            "high" if model in openai_reasoning_models else None
        )

        response = client.chat.completions.create(
            model=model,
            messages=messages_for(python),
            reasoning_effort=reasoning_effort
        )

        reply = response.choices[0].message.content

    reply = reply.replace("```cpp", "").replace("```", "")

    write_output(reply)

    return reply

pi = """
import time

def calculate(iterations, param1, param2):
    result = 1.0
    for i in range(1, iterations+1):
        j = i * param1 - param2
        result -= (1/j)
        j = i * param1 + param2
        result += (1/j)
    return result

start_time = time.time()
result = calculate(200_000_000, 4, 1) * 4
end_time = time.time()

print(f"Result: {result:.12f}")
print(f"Execution Time: {(end_time - start_time):.6f} seconds")
"""

def run_python(code):
    globals_dict = {"__builtins__": __builtins__}

    buffer = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buffer

    try:
        exec(code, globals_dict)
        output = buffer.getvalue()
    except Exception as e:
        output = f"Error: {e}"
    finally:
        sys.stdout = old_stdout

    return output

with gr.Blocks() as ui:
    with gr.Row():
        python = gr.Textbox(label="Python code:", lines=28, value=pi)
        cpp = gr.Textbox(label="C++ code:", lines=28)
    with gr.Row():
        model = gr.Dropdown(models, label="Select model", value=models[0])
        convert = gr.Button("Convert code")
    with gr.Row():
        feedback = gr.Textbox(label="Feedback", placeholder= "eg. the code is not giving right output")

    convert.click(port, inputs=[model, python], outputs=[cpp])

ui.launch(inbrowser=True)
 
