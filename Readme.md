# โปรเจ็กต์: vLLM Quick Test

คู่มือนี้สรุปวิธีเตรียมระบบ ติดตั้ง และทดสอบการใช้งาน vLLM อย่างง่าย (พร้อม fallback เป็น Hugging Face Transformers หาก vLLM ใช้งานไม่ได้บนเครื่องคุณ) โดยทุกตัวอย่างเป็นภาษาไทยเพื่อให้เข้าใจได้รวดเร็ว

---
## 1. ภาพรวมโปรเจ็กต์
ไฟล์หลักสำหรับทดสอบคือ `test_vllm.py` ซึ่งจะ:
1. พยายามโหลดโมดูล `vllm` เพื่อใช้ประสิทธิภาพสูงสุดในการทำ Inference
2. หากใช้ไม่ได้ (เช่น Windows + Python 3.13 พบ `ModuleNotFoundError: vllm._C`) จะสลับไปใช้ `transformers` อัตโนมัติ
3. ใช้โมเดลค่าเริ่มต้นขนาดเล็กฟรี: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

---
## 2. โครงสร้างไฟล์ (ย่อ)
```
vllm_project/
 ├─ Readme.md              (ไฟล์คู่มือนี้)
 ├─ requirements.txt       (รายชื่อไลบรารีพื้นฐาน – แก้/เพิ่มภายหลังได้)
 ├─ test_vllm.py           (สคริปต์ทดสอบหลัก)
 └─ vllm_env/              (Virtual Environment – สร้างภายหลัง, ไม่จำเป็นต้อง commit)
```

---
## 3. ข้อกำหนดระบบ (Prerequisites)
| หัวข้อ | แนะนำ | หมายเหตุ |
|--------|--------|----------|
| GPU | NVIDIA (VRAM ≥ 8GB สำหรับโมเดล ~7B; TinyLlama ใช้น้อย) | ใช้ได้แบบ CPU แต่ช้า |
| ไดร์เวอร์ | รุ่นล่าสุดที่รองรับ CUDA 12.x | ตรวจด้วย `nvidia-smi` |
| ระบบปฏิบัติการ | Linux / WSL2 Ubuntu (แนะนำ) | Windows ติดตั้ง vLLM ลำบากกว่ามาก |
| Python | 3.10 หรือ 3.11 | หลีกเลี่ยง 3.13 ช่วงนี้กับ vLLM |
| พื้นที่ดิสก์ | ≥ 5GB (ดาวน์โหลดโมเดล/แคช) | โมเดลใหญ่ต้องมากกว่านี้ |

---
## 4. ขั้นตอนการติดตั้ง

### ขั้นตอนที่ 1: การเตรียมความพร้อมของเครื่อง
#### 1.1 ตรวจสอบ NVIDIA GPU
เปิด Terminal (PowerShell / bash) แล้วรัน:
```powershell
nvidia-smi
```
หากเห็นตารางข้อมูลการ์ดจอ แสดงว่าพร้อม (จดเวอร์ชัน CUDA ที่โชว์ เช่น 12.2, 12.4 ,12.6, 12.8 เพื่อเลือก PyTorch ให้ตรง)

#### 1.2 สร้างโฟลเดอร์โปรเจ็กต์ + Virtual Environment
PowerShell:
```powershell
mkdir vllm_project
cd vllm_project
python -m venv vllm_env
./vllm_env/Scripts/Activate.ps1   # หรือ .\vllm_env\Scripts\activate
```
หลัง activate จะเห็น `(vllm_env)` นำหน้าพาธ

#### 1.3 ติดตั้ง PyTorch ให้ตรงกับ CUDA
ไปที่ https://pytorch.org/get-started/locally/ เลือกค่าให้ตรง แล้วรันคำสั่งที่เว็บให้ (ตัวอย่าง CUDA 12.8):
```powershell
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
หากใช้ CPU เท่านั้น (ช้า):
```powershell
pip install torch torchvision
```

### ขั้นตอนที่ 2: การติดตั้ง vLLM
```powershell
pip install --upgrade pip
pip install "vllm==0.5.*"
```
ถ้าอยู่บน Windows แล้ว error เกี่ยวกับ `vllm._C` ให้เปลี่ยนไปใช้ WSL2 Ubuntu หรือข้ามไปใช้ fallback (สคริปต์ทำให้อัตโนมัติ)

### ขั้นตอนที่ 3: การทดสอบการติดตั้ง
สร้าง (หรือใช้ที่มีอยู่แล้ว) ไฟล์ `test_vllm.py` (รวมมาให้แล้ว):
```python
from vllm import LLM, SamplingParams
```
รัน:
```powershell
python test_vllm.py
```
ผลลัพธ์คาดหวัง:
```
[BACKEND] ใช้งาน: vllm
คำสั่ง: 'Hello, my name is', ข้อความที่สร้าง: ...
```
หรือ (ถ้า vLLM ใช้ไม่ได้):
```
[ข้อมูล] vLLM ใช้ไม่ได้ (... vllm._C ...) -> เปลี่ยนไปใช้ transformers backend
[BACKEND] ใช้งาน: transformers
คำสั่ง: 'Hello, my name is', ข้อความที่สร้าง: ...
```

---
## 5. อธิบายการทำงานของ `test_vllm.py`
1. กำหนด `MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"` (เล็ก ดาวน์โหลดเร็ว ใช้แรม/VRAM ต่ำ)
2. `try:` สร้าง `LLM` จาก vLLM หากสำเร็จจะใช้เส้นทาง high-performance (เทียบกับ `generate` ภายใน)
3. หาก `ImportError / ModuleNotFoundError` จะพิมพ์คำแนะนำ แล้วโหลดโมเดลผ่าน `AutoModelForCausalLM` + `AutoTokenizer`
4. กำหนด prompts 3 บรรทัด และแสดงผลสรุป

คุณสามารถแก้ `prompts` หรือ `MODEL_NAME` ได้ตามต้องการ (โมเดลใหญ่ขึ้นต้องมี VRAM มากขึ้น และอาจต้องใส่ token หากเป็น gated)

---
## 6. การเลือกโมเดลอื่น (ตัวอย่าง)
| โมเดล | ขนาด (ประมาณ) | หมายเหตุ |
|-------|----------------|----------|
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 1.1B | ดีสำหรับทดสอบรวดเร็ว |
| mistralai/Mistral-7B-Instruct-v0.2 | 7B | คุณภาพดี ต้อง VRAM ~14GB+ (fp16) |
| meta-llama/Meta-Llama-3-8B-Instruct | 8B | Gated – ต้องยอมรับเงื่อนไขใน HuggingFace |
| google/gemma-2b-it | 2B | อาจ gated / ต้อง login |

เปลี่ยนโมเดล: แก้ตัวแปร `MODEL_NAME` แล้วลบแคช (ถ้าต้อง) ที่ `~/.cache/huggingface/hub`

---
## 7. ปัญหาที่พบบ่อย & วิธีแก้
| อาการ | สาเหตุ | วิธีแก้ |
|--------|--------|---------|
| `ModuleNotFoundError: vllm._C` | ไม่มี wheel ที่รองรับ Windows / Python เวอร์ชันนี้ | ใช้ WSL2 Ubuntu + Python 3.10/3.11 หรือตัว fallback transformers |
| OOM / CUDA out of memory | โมเดลใหญ่เกิน VRAM | ลดขนาดโมเดล, ใช้ `--tensor-parallel-size`, หรือใช้ `TinyLlama` |
| 401 / GatedRepoError | โมเดลต้องการสิทธิ์ | รัน `huggingface-cli login` หรือเลือกโมเดลเปิด |
| ดาวน์โหลดช้า / timeouts | อินเทอร์เน็ตขาดช่วง | ตั้งค่า HF_MIRROR หรือดาวน์โหลดล่วงหน้า |
| ช้าบน CPU | ไม่มี GPU | ใช้โมเดลเล็ก, ลด `max_tokens`, พิจารณาเช่า GPU cloud |

---
## 8. แนะนำการใช้งานบน WSL2 (สรุปสั้น)
```powershell
wsl --install -d Ubuntu
# เปิด Ubuntu terminal
sudo apt update && sudo apt install -y python3.11-venv git
python3.11 -m venv vllm_env
source vllm_env/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "vllm==0.5.*" transformers
python test_vllm.py
```

---
## 9. การอัปเดต / ลบสภาพแวดล้อม
```powershell
deactivate        # ออกจาก venv
Remove-Item -Recurse -Force vllm_env  # ลบ venv (Windows PowerShell)
```

---
## 10. คำสั่งสรุปที่ใช้บ่อย (PowerShell)
```powershell
./vllm_env/Scripts/Activate.ps1
python test_vllm.py
pip list
pip install <package>
```

---
## 11. การขยายต่อ (Next Steps)
ไอเดียเพิ่ม:
1. สร้าง REST API ด้วย FastAPI + vLLM (รองรับ `/generate`)
2. เพิ่มอินเทอร์เฟซ Streamlit สำหรับเดโม
3. ทดลองวิธี quantization (AWQ / GPTQ) เพื่อให้โมเดลใหญ่ลงบน VRAM น้อย
4. เพิ่มสคริปต์ benchmark (วัด tokens/sec เทียบ transformers vs vLLM)

---
## 12. ใบอนุญาต (License)
ยังไม่ได้กำหนด (คุณสามารถเพิ่ม MIT / Apache-2.0 ภายหลัง)

---
## 13. สรุปสั้น
รันได้บน Windows แม้ vLLM จะไม่สมบูรณ์เพราะมี fallback. หากต้องการประสิทธิภาพสูง ให้ย้ายไป WSL2 หรือ Linux จริง พร้อม CUDA และ Python เวอร์ชันที่รองรับ แล้วติดตั้ง vLLM ตามขั้นตอนด้านบน

หากมีคำถามเพิ่มเติมให้ดูบล็อก error ที่พิมพ์โดยสคริปต์ `test_vllm.py` ก่อน แล้วจึงปรับแต่ง

ขอให้สนุกกับการทดลองโมเดลภาษา!
