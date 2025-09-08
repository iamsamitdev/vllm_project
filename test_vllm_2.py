from vllm import LLM, SamplingParams

# รายชื่อโมเดลที่คุณสามารถทดลองได้ เช่น
# "meta-llama/Meta-Llama-3-8B-Instruct"
# "mistralai/Mistral-7B-Instruct-v0.2"
# "google/gemma-2b-it"
# ไม่ต้อง login
# "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# 1. เลือกโมเดลและสร้าง instance ของ LLM
# vLLM จะดาวน์โหลดโมเดลให้โดยอัตโนมัติในการรันครั้งแรก
# tensor_parallel_size=1 หมายถึงใช้ GPU 1 ตัว

llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", tensor_parallel_size=1)
# llm = LLM(model="Qwen/Qwen2.5-7B-Instruct",tensor_parallel_size=1)

# llm = LLM(
#       model="openai/gpt-oss-20b",
#       tensor_parallel_size=1,
#       max_model_len=4096,
#       gpu_memory_utilization=0.9
#)

# 2. กำหนด Prompt หรือคำถามที่ต้องการถาม
prompts = [
    "Hello, my name is",
    "The capital of Thailand is",
    "The first president of the United States was",
]

# 3. ตั้งค่าการ Sampling
# temperature ควบคุมความสร้างสรรค์, max_tokens คือความยาวสูงสุดของคำตอบ
sampling_params = SamplingParams(temperature=0.7, max_tokens=50)

# 4. ทำการ Inference
outputs = llm.generate(prompts, sampling_params)

# 5. แสดงผลลัพธ์
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated: {generated_text!r}")