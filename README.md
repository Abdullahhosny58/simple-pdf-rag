# Simple PDF RAG 📚

تطبيق **RAG (Retrieval-Augmented Generation)** بسيط ومتكامل للإجابة على أسئلتك من أي ملف PDF.

مبني باستخدام **Streamlit** للواجهة، **ChromaDB** كقاعدة بيانات متجهات، وموديلات **LLM / Embeddings** عبر **OpenCode Gateway** (متوافق مع OpenAI API).

---

## ✨ المميزات

- 📤 رفع ملف PDF وسحب النص منه تلقائيًا.
- ✂️ تقطيع النص إلى **Chunks** مع **Overlap** للحفاظ على السياق بين الأجزاء.
- 🧠 تحويل الأجزاء إلى **Embeddings** وتخزينها في **ChromaDB** بشكل دائم (Persistent).
- 🔍 استرجاع أكثر الأجزاء صلة بالسؤال (**Similarity Search** بمسافة Cosine).
- 💬 توليد إجابة من الـ LLM **بالاعتماد على الأجزاء المسترجعة فقط** (لتقليل الهلوسة).
- 🎛️ اختيار موديل الـ LLM وموديل الـ Embeddings من الـ Sidebar.
- 💾 حفظ البيانات على القرص (`./chroma_db`) فلا تضيع عند إعادة التشغيل.
- 🧩 التعامل مع تغيير موديل الـ Embeddings عبر إنشاء Collection منفصلة لكل موديل (تفاديًا لتعارض الأبعاد).

---

## 🗂️ هيكل المشروع

```
Chroma DB/
├── .env.example                 # نموذج متغيرات البيئة (انسخه إلى .env وضع مفاتيحك)
├── .gitignore
├── requirements.txt
├── README.md
└── rag_fandamaentals/
    ├── rag_pdf_simple.py        # الكود الرئيسي (Streamlit + RAG + Chroma)
    └── chroma_db/               # (يُنشأ تلقائيًا) قاعدة بيانات المتجهات المحلية
```

> ملاحظة: فولدر `rag_fandamaentals` يحتوي على الكود الأساسي. شغّل الأوامر من داخله.

---

## ⚙️ الإعداد والتشغيل

### 1) أنشئ بيئة افتراضية وثبّت المتطلبات

```bash
python -m venv venv
```

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### 2) إعداد ملف `.env`

انسخ `.env.example` إلى `.env` وضع فيه بياناتك:

```env
OPENCODE_API_KEY=your_opencode_api_key_here
OPENCODE_BASE_URL=https://opencode.ai/inference/go/openai/v1
OPENCODE_MODEL=deepseek-v4.1-flash
```

| المتغير | الوصف |
| --- | --- |
| `OPENCODE_API_KEY` | مفتاح الـ API الخاص بك |
| `OPENCODE_BASE_URL` | عنوان الـ Gateway المتوافق مع OpenAI |
| `OPENCODE_MODEL` | موديل الـ Chat الافتراضي |
| `OPENCODE_SESSION` | (اختياري) معرّف ثابت للجلسة لتحسين الـ Routing والـ Caching |

> ⚠️ ملف `.env` مستثنى من Git (موجود في `.gitignore`) — لا ترفع مفاتيحك أبدًا.

### 3) شغّل التطبيق

```bash
cd rag_fandamaentals
streamlit run rag_pdf_simple.py
```

ثم افتح المتصفح على:

```
http://localhost:8501
```

---

## 🧠 إزاي النظام شغال؟

```
┌─────────────────────────────────────────────────────────────────────┐
│                           1) Indexing                                │
│                                                                      │
│  PDF ──► PyPDF2 ──► نص خام ──► Chunking (Overlap) ──► Embeddings     │
│                                                           │          │
│                                                           ▼          │
│                                                   ChromaDB (Persistent)
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                           2) Querying                               │
│                                                                      │
│  سؤال المستخدم ──► Embedding ──► Similarity Search (Cosine, Top-3)   │
│                                              │                       │
│                                              ▼                       │
│                                    الـ Chunks الأقرب                   │
│                                              │                       │
│                                              ▼                       │
│                  Prompt = (تعليمات + الـ Chunks + السؤال) ──► LLM      │
│                                              │                       │
│                                              ▼                       │
│                                           الإجابة                     │
└─────────────────────────────────────────────────────────────────────┘
```

### مكوّنات الكود (`rag_pdf_simple.py`)

| المكوّن | الوظيفة |
| --- | --- |
| **`SimpleModelSelector`** | قوائم اختيار موديل الـ LLM وموديل الـ Embeddings (مع عرض عدد الأبعاد). |
| **`SimplePDFProcessor`** | قراءة الـ PDF واستخراج النص (`read_pdf`) ثم تقطيعه (`create_chunks`). |
| **`OpenCodeEmbeddingFunction`** | دالة التضمين التي تستدعي الـ Embeddings API عبر OpenCode. |
| **`SimpleRAGSystem`** | قلب النظام: إعداد ChromaDB + الـ Embeddings + الـ LLM، إضافة المستندات، الاسترجاع، وتوليد الإجابة. |
| **`main()`** | واجهة Streamlit: اختيار الموديلات، رفع PDF، طرح السؤال، وعرض الإجابة مع السياق المسترجع. |

---

## ✂️ التقطيع (Chunking)

- **`CHUNK_SIZE = 1000`**: أقصى حجم للقطعة (بالحروف).
- **`CHUNK_OVERLAP = 200`**: عدد الحروف التي تُكرر من نهاية القطعة السابقة في بداية التالية، للحفاظ على السياق عند الحدود.
- **محاولة القطع عند نهاية الجملة**: إذا وُجدت نقطة `.` داخل القطعة، يُقصّ عندها النص لتجنّب قطع الجُمل في المنتصف.
- يتم توليد **ID فريد** لكل قطعة (`uuid4`) مع `metadata` يحتوي على اسم المصدر (`source`).

---

## 🎛️ الموديلات المدعومة

### Chat / LLM Models
- `deepseek-v4.1-flash` (الافتراضي)
- أي موديل Chat متاح عبر الـ Gateway (يمكن إضافته في `SimpleModelSelector.llm_models`).

### Embedding Models (مع الأبعاد)
| الموديل | الأبعاد |
| --- | --- |
| `text-embedding-3-small` | 1536 |
| `gemini-embedding-2` | 3072 |
| `qwen3-embedding-8b` | 4096 |

> 💡 كل موديل Embeddings له **Collection منفصلة** باسم `documents_<model>` لتفادي تعارض الأبعاد عند التغيير بين الموديلات.

---

## 📝 ملاحظات

- الـ PDF يجب أن يكون **نصيًا** (وليس صورًا ممسوحة ضوئيًا) لأن `PyPDF2` يستخرج النص فقط.
- عند تغيير موديل الـ Embeddings من الـ Sidebar ستظهر رسالة تنبيه لرفع المستند مرة أخرى.
- الـ PDF المرفوع يُعالج مرة واحدة فقط لكل جلسة (مُخزّن في `st.session_state`).
- مسار قاعدة البيانات `./chroma_db` يُنشأ نسبةً لمكان تشغيل الأمر، لذا يُفضّل التشغيل من داخل فولدر `rag_fandamaentals`.

---

## 🔒 الأمان

- لا ترفع ملف `.env` أبدًا — يحتوي على مفتاح الـ API.
- اعتمد على `.env.example` لمشاركة الإعدادات.

---

## 📜 الترخيص

MIT
