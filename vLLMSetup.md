## คู่มือการตั้งค่า vLLM Server (Qwen/Qwen2.5-7B-Instruct)

เอกสารนี้สรุปขั้นตอนจากศูนย์จนเปิดเป็น API Server ที่ให้บริการรูปแบบ OpenAI Compatible พร้อมตัวอย่าง cURL ทั้งแบบธรรมดาและ Streaming โดยแบ่งเป็น 5 Phase ตามภาพอ้างอิงที่จัดเตรียมไว้

> หมายเหตุ: โมเดล Qwen/Qwen2.5-7B-Instruct ต้องใช้ GPU VRAM ประมาณ 14–16GB (FP16) ถ้า VRAM น้อยสามารถเปิด `--gpu-memory-utilization` หรือใช้การ quantization (เพิ่มเติมภายหลัง) หรือเลือกโมเดลเล็กกว่าทดแทน

---
### Phase 1: 🖥️ การเตรียมเซิร์ฟเวอร์ (Server Preparation)
1. สร้างเซิร์ฟเวอร์ (Cloud Droplet / VM / Instance):
	 - เลือกผู้ให้บริการ Cloud (เช่น DigitalOcean, AWS, GCP, Vultr, RunPod ฯลฯ)
	 - เลือกแผนที่มี NVIDIA GPU พร้อม VRAM พอ (อย่างน้อย ~14GB สำหรับ Qwen 7B ไม่ quantized)
	 - ระบบปฏิบัติการแนะนำ: Ubuntu 22.04 LTS (x86_64)
	 - ตั้งชื่อโหนด (เช่น `ubuntu-gpu-qwen`) เพื่อจัดระเบียบ
2. เชื่อมต่อเข้าเครื่อง:
	 - ใช้ SSH (บน Windows แนะนำ PowerShell หรือ Windows Terminal) ด้วย Public IP ของเครื่อง
	 - เก็บข้อมูล IP, Username (ปกติ `root` หรือผู้ใช้ที่ระบุ) และ SSH key ไว้
3. (แนะนำ) ตั้ง Firewall / Security Group:
	 - อนุญาตเพียงพอร์ต: 22 (SSH), 8000 (vLLM API), 80/443 (ถ้าจะ Reverse Proxy)
	 - ปิดพอร์ตอื่นเพื่อความปลอดภัย

---
### Phase 2: ⚙️ การตั้งค่าสภาพแวดล้อม (Environment Setup)
#### 2.1 อัปเดตระบบพื้นฐาน
```bash
sudo apt update && sudo apt upgrade -y
```
#### 2.2 ติดตั้งเครื่องมือพื้นฐาน
```bash
sudo apt install -y build-essential python3.11 python3.11-venv python3.11-dev git curl htop wget unzip
```
> ใช้ Python 3.10 หรือ 3.11 จะเสถียรกว่า 3.12/3.13 กับ vLLM ณ ตอนเขียน

#### 2.3 ติดตั้งไดร์เวอร์ NVIDIA (ถ้า Image ยังไม่มี)
ตรวจสอบก่อน:
```bash
nvidia-smi || echo "Driver not installed"
```
ถ้ายังไม่มี ให้ติดตั้ง (ตัวอย่าง generic):
```bash
sudo apt install -y ubuntu-drivers-common
sudo ubuntu-drivers install
sudo reboot
```
> บางผู้ให้บริการ Cloud ใช้คำสั่ง/สคริปต์ของตนเอง หรือ Image ที่มี Driver + CUDA Toolkit อยู่แล้ว (หลัง reboot ให้ SSH กลับ) เช่น บน DigitalOcean เลือก GPU Droplet ที่มี CUDA มาให้เลย

```
sudo apt install nvidia-driver-535-server
```

#### 2.4 ตรวจสอบหลังรีบูต
```bash
nvidia-smi
```
ควรเห็น CUDA Version และรายชื่อ GPU

#### 2.5 ตั้งไดเรกทอรีโครงการ
```bash
mkdir -p ~/vllm_project && cd ~/vllm_project
```

#### 2.6 สร้าง Virtual Environment
```bash
python3.11 -m venv vllm_env
source vllm_env/bin/activate
python -V        # ตรวจเวอร์ชัน
pip install --upgrade pip wheel setuptools
```

---
### Phase 3: 🧠 การติดตั้งไลบรารี AI (AI Libraries Installation)
#### 3.1 ติดตั้ง PyTorch ให้ตรงกับ CUDA
เช็คอีกครั้งเวอร์ชัน CUDA จาก `nvidia-smi` (เช่น 12.4) แล้วเข้าหน้า https://pytorch.org/get-started/locally/ เพื่อดึงคำสั่งล่าสุด หรือใช้ตัวอย่าง (CUDA 12.x):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```
ทดสอบ:
```bash
python - <<'PY'
import torch;print('Torch:',torch.__version__,'CUDA?',torch.cuda.is_available(),'Device:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY
```

#### 3.2 ติดตั้ง vLLM + ไลบรารีประกอบ
```bash
pip install "vllm==0.5.*" transformers accelerate sentencepiece huggingface-hub
```

#### 3.3 (ทางเลือก) เพิ่มประสิทธิภาพ
```bash
pip install flash-attn --no-build-isolation
```
> อาจใช้เวลานานและใช้งานได้เฉพาะสถาปัตยกรรมที่รองรับ; ข้ามได้ถ้าไม่จำเป็น

#### 3.4 Login เข้าสู่ Hugging Face (ถ้าจำเป็นสำหรับโมเดล gated)
```bash
huggingface-cli login
```
โมเดล Qwen 2.5 7B Instruct ปกติเปิดให้ใช้ได้ (ตรวจหน้าโมเดลอีกครั้งหากมีอัปเดตสิทธิ์)

#### 3.5 ตรวจพื้นที่ดิสก์ (ก่อนดาวน์โหลดโมเดลใหญ่)
```bash
df -h | head
```

---
### Phase 4: 🚀 การรันโมเดล (Running the Model)
#### 4.1 สร้างไฟล์ทดสอบ `test_vllm_2.py`
ตัวอย่างโค้ด (มี handling ขั้นพื้นฐาน และจำกัดการใช้ VRAM):
```python
from vllm import LLM, SamplingParams

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"  # เปลี่ยนเป็นโมเดลอื่นได้หาก VRAM ไม่พอ

try:
		llm = LLM(
				model=MODEL_NAME,
				tensor_parallel_size=1,       # ใช้ 1 GPU
				gpu_memory_utilization=0.9,   # จองไม่เต็ม 100% ป้องกัน OOM จาก process อื่น
				max_model_len=4096,
		)
except Exception as e:
		print("[ERROR] Initializing LLM:", e)
		raise SystemExit(1)

prompts = [
		"Hello, my name is",
		"The capital of Thailand is",
		"Explain what Qwen model is in one sentence",
]

sampling = SamplingParams(temperature=0.7, max_tokens=120, top_p=0.95)
print("[INFO] Generating...")
outputs = llm.generate(prompts, sampling)
for out in outputs:
		print("\n---")
		print("Prompt:", out.prompt)
		print("Generated:", out.outputs[0].text.strip())
```

#### 4.2 รันทดสอบ
```bash
python test_vllm_2.py
```
หากทุกอย่างถูกต้องจะเห็นผลลัพธ์ข้อความที่สร้างต่อท้ายแต่ละ prompt

> ถ้าเจอ OOM: ลด `max_tokens`, ลอง `--gpu-memory-utilization 0.8` หรือเปลี่ยนโมเดลเล็กลง (เช่น Qwen1.5-1.8B, TinyLlama)

---
### Phase 5: 🏋️ (ทางเลือก) การรันในโหมด Server สำหรับใช้งานจริง
#### 5.1 เปิด OpenAI-Compatible API Server
```bash
python -m vllm.entrypoints.openai.api_server \
	--model "Qwen/Qwen2.5-7B-Instruct" \
	--gpu-memory-utilization 0.9 \
	--max-model-len 4096 \
	--port 8000
```
เซิร์ฟเวอร์จะฟังที่ `http://0.0.0.0:8000` (ภายนอกเข้าผ่าน Public IP เช่น `http://<YOUR_IP>:8000`)

> เพื่อความปลอดภัยใน production: ใช้ Reverse Proxy (Nginx/Caddy) + TLS, จำกัด IP, ใส่ Authentication Layer เองก่อนเปิดสู่สาธารณะ

#### 5.2 ทดสอบแบบ Chat Completions (Non-Streaming)
```bash
curl http://<YOUR_IP>:8000/v1/chat/completions \
	-H "Content-Type: application/json" \
	-d '{
		"model": "Qwen/Qwen2.5-7B-Instruct",
		"messages": [
			{"role": "user", "content": "สวัสดี! คุณคือใคร?"}
		]
	}'
```

#### 5.3 ทดสอบแบบ Streaming
```bash
curl http://<YOUR_IP>:8000/v1/chat/completions \
	-H "Content-Type: application/json" \
	-d '{
		"model": "Qwen/Qwen2.5-7B-Instruct",
		"messages": [
			{"role": "user", "content": "ช่วยอธิบายโมเดล Qwen สั้นๆ"}
		],
		"stream": true
	}'
```
คุณจะเห็นบรรทัด `data: {...}` ถูกส่งกลับเป็นช่วงๆ จนกว่าจะจบ (คล้าย OpenAI)

#### 5.4 ตัวอย่างโค้ด Python เรียก API
```python
import requests, json

URL = "http://<YOUR_IP>:8000/v1/chat/completions"
payload = {
		"model": "Qwen/Qwen2.5-7B-Instruct",
		"messages": [
				{"role": "user", "content": "สรุปแนวคิดของ Reinforcement Learning 1 ย่อหน้า"}
		],
		"temperature": 0.7,
		"max_tokens": 256
}
r = requests.post(URL, json=payload, timeout=300)
print(r.status_code)
print(json.dumps(r.json(), ensure_ascii=False, indent=2))
```

---
### ภาคผนวก: การแก้ปัญหาที่พบบ่อย
| ปัญหา | อาการ | วิธีแก้ |
|-------|-------|--------|
| Driver ไม่ตรง | `nvidia-smi` error / ไม่เจอ GPU | ใช้ Image พร้อม Driver หรือรัน `ubuntu-drivers install` แล้ว reboot |
| OOM (CUDA) | RuntimeError: CUDA out of memory | ลด `--gpu-memory-utilization`, ลด `max_tokens`, ใช้ quantization หรือโมเดลเล็กลง |
| โหลดช้า | ดาวน์โหลดยาวนานครั้งแรก | ตรวจอินเทอร์เน็ต, ใช้ `hf_transfer` (เครื่องมือเร่ง mirror) |
| Latency สูง | ตอบช้า | เปิด Streaming, ปรับ `max_tokens`, ใช้ instance GPU แรงกว่า |
| 405 / 404 | เรียก endpoint ผิด | ใช้ `/v1/chat/completions` (POST) เท่านั้นสำหรับ chat |
| โมเดลไม่รองรับ | Error รูปแบบ tokenizer | ตรวจว่าพิมพ์ชื่อโมเดลถูก และมีสิทธิ์เข้าถึง |

---
### เคล็ดลับเพิ่มประสิทธิภาพ
1. ใช้ `--trust-remote-code` เฉพาะเมื่อมั่นใจในแหล่งที่มาของโมเดล
2. ถ้าต้องการหลายคำตอบในครั้งเดียว ใช้ `n` (ยังไม่ครบทุก backend ของ vLLM)
3. ประเมิน tokens/sec ที่ log ด้านล่างของ server เพื่อจูนค่า batch
4. ปรับขนาดพอร์ตและใช้งาน Reverse Proxy เพื่อรองรับ HTTPS / CORS
5. ตั้งค่า environment `HF_HOME=/data/hf_cache` เพื่อย้ายแคชไปดิสก์ขนาดใหญ่

---
### สรุปสั้น
หลังจบ Phase 5 คุณมี OpenAI-compatible endpoint พร้อมโมเดล Qwen/Qwen2.5-7B-Instruct ให้บริการ สามารถผนวกเข้ากับ LangChain, llama-index หรือแอปอื่นได้ทันที (ตั้งค่า `openai_api_base` ไปที่ URL ของคุณ และ `model` ให้ตรง) หากต้องการขยายรองรับหลายโมเดลให้รันหลาย instance ต่างพอร์ตแล้วทำ Load Balancer ด้านหน้า

ขอให้สนุกกับการสร้าง AI Service ของคุณ!

