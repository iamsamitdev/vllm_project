"""
สคริปต์ทดสอบการสร้างข้อความด้วย AI อย่างง่าย

สคริปต์นี้จะพยายามใช้ vLLM ก่อนเพื่อประสิทธิภาพที่ดีที่สุด หาก vLLM ใช้ไม่ได้ 
(ซึ่งเป็นเรื่องปกติบน Windows หรือ Python 3.13 ที่ไฟล์ส่วนขยาย vllm._C ขาดหายไป) 
จะเปลี่ยนไปใช้ Hugging Face transformers แทน เพื่อให้ยังคงทดลองได้

วิธีการติดตั้ง vLLM ให้ทำงานได้อย่างถูกต้อง:
 1. ใช้ Linux (แนะนำ WSL2 Ubuntu) + Python 3.10/3.11
 2. ติดตั้งไดร์เวอร์ NVIDIA GPU ล่าสุด (รองรับ CUDA 12.x)
 3. ใน WSL2: python -m venv vllm_env && source vllm_env/bin/activate
 4. pip install --upgrade pip
 5. pip install torch --index-url https://download.pytorch.org/whl/cu124
 6. pip install "vllm==0.5.*" (หรือเวอร์ชันที่ตรงกับเอกสาร)

หากใช้ Windows โดยตรง คาดหวัง ModuleNotFoundError: vllm._C
"""

# หมายเหตุ: ค่าเดิม "google/gemma-2b-it" เป็นโมเดลที่มีข้อจำกัด (ต้องขออนุญาตและเข้าสู่ระบบ HF)
# ใช้โมเดลที่เปิดให้ใช้ฟรีเป็นค่าเริ่มต้น เพื่อหลีกเลี่ยงข้อผิดพลาด 401
# คุณสามารถเปลี่ยนเป็นโมเดลอื่นได้ (ตรวจสอบว่าคุณมีสิทธิ์เข้าถึงและเข้าสู่ระบบแล้ว):
#   - mistralai/Mistral-7B-Instruct-v0.2 (เปิดใช้ฟรี)
#   - TinyLlama/TinyLlama-1.1B-Chat-v1.0 (ขนาดเล็กมาก เหมาะสำหรับทดสอบ)
#   - meta-llama/Meta-Llama-3-8B-Instruct (มีข้อจำกัด ต้องยอมรับเงื่อนไขและมี token)
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

backend = None  # ตัวแปรเก็บว่าใช้ backend อะไร

try:
    from vllm import LLM, SamplingParams  # type: ignore
    # 1. สร้าง instance ของ LLM (จะดาวน์โหลดโมเดลอัตโนมัติครั้งแรก)
    llm = LLM(model=MODEL_NAME, tensor_parallel_size=1)
    sampling_params = SamplingParams(temperature=0.7, max_tokens=50)
    backend = "vllm"
except (ModuleNotFoundError, ImportError) as e:  # vllm._C หายไป หรือ vllm ไม่ได้ติดตั้ง
    print("[ข้อมูล] vLLM ใช้ไม่ได้ (", e, ") -> เปลี่ยนไปใช้ transformers backend")
    print("[คำแนะนำ] สำหรับประสิทธิภาพ vLLM เต็มรูปแบบ ให้รันใน WSL2 Ubuntu กับ Python 3.11 และติดตั้ง vllm ใหม่")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    from huggingface_hub.errors import GatedRepoError
    import sys
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        if torch.cuda.is_available():
            model = model.to("cuda")  # ย้ายโมเดลไป GPU หากมี CUDA
    except GatedRepoError as ge:
        print("[ข้อผิดพลาด] โมเดลนี้มีข้อจำกัดหรือต้องการการยืนยันตัวตน: " + str(ge))
        print("[วิธีแก้] เลือกโมเดลเปิด (เช่น TinyLlama/TinyLlama-1.1B-Chat-v1.0) หรือเข้าสู่ระบบ:")
        print("      huggingface-cli login  (แล้วรันใหม่) หรือตั้ง environment variable HF_TOKEN")
        sys.exit(1)
    backend = "transformers"

# 2. กำหนด Prompt หรือคำถามที่ต้องการให้ AI ตอบ
prompts = [
    "Hello, my name is",
    "The capital of Thailand is",
    "The first president of the United States was",
]

print(f"[BACKEND] ใช้งาน: {backend}")

if backend == "vllm":
    # 3 & 4. การสร้างข้อความผ่าน vLLM
    outputs = llm.generate(prompts, sampling_params)
    # 5. แสดงผลลัพธ์
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"คำสั่ง: {prompt!r}, ข้อความที่สร้าง: {generated_text!r}")
else:
    # วนลูปสำหรับ HuggingFace transformers (fallback)
    import torch
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=50,      # จำนวนคำใหม่สูงสุด
                temperature=0.7,        # ความสร้างสรรค์
                do_sample=True,         # ใช้การสุ่ม
            )
        generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(f"คำสั่ง: {prompt!r}, ข้อความที่สร้าง: {generated!r}")