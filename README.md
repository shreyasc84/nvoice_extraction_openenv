---
title: Invoice Extraction OpenEnv
emoji: 🧾
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
tags:
  - openenv
---

# Invoice Data Extraction — OpenEnv

An OpenEnv environment simulating real-world invoice data extraction. An AI agent receives raw invoice text (simulating OCR output) and must extract structured fields: vendor details, amounts, dates, line items, and payment terms.

## Motivation

Accounts payable teams across India and globally process thousands of invoices monthly, manually keying data into Tally, SAP, or ERP systems. This environment benchmarks an AI agent's ability to handle the full spectrum of real invoices: Indian GST invoices with CGST/SGST/IGST splits, lakh/crore notation, HSN codes, TDS deductions, e-invoicing references — plus international invoices in EUR, GBP, JPY, MXN, and AUD.

## Invoice Corpus

**15 invoices total — 9 Indian (60%), 6 international (40%)**

**Indian invoices** (primary):
- Electronics supplier (Bengaluru) — clean GST with CGST+SGST
- Trading company (Delhi) — school supplies with 18% GST
- Facility services (Mumbai) — IGST inter-state supply
- Catering services (Chennai) — 5% GST on food
- IT consulting (Bengaluru) — inter-state IGST, e-invoice, early payment discount
- Pharmaceutical distributor (Noida) — batch/expiry tracking, trade discount, drug license
- Freelancer (Bengaluru) — TDS deduction, loyalty discount, UPI payment
- BHEL (Delhi) — OCR-degraded scan, crore-level amounts, milestone payments
- TCS (Mumbai) — consolidated invoice + credit note, SAC codes, complex adjustments

**International invoices**:
- USA — office supplies (USD)
- Germany — industrial parts, bilingual (EUR)
- UK — logistics with VAT (GBP)
- Mexico — software development, Spanish (MXN)
- Japan — OCR-degraded commercial invoice (JPY)
- Australia — engineering with early payment discount (AUD)

## Action Space

Each step, the agent submits a JSON object with extracted fields:

```json
{
  "vendor_name": "Rajesh Electronics Pvt. Ltd.",
  "invoice_number": "RE/2024-25/0156",
  "date": "2024-03-15",
  "total_amount": 486160.00,
  "currency": "INR",
  "tax_amount": 74160.00,
  "subtotal": 412000.00,
  "discount": 0.0,
  "due_date": "2024-04-14",
  "payment_terms": "Net 30",
  "line_items": [
    {"description": "Dell Monitor 27\" 4K", "quantity": 10, "unit_price": 32500.00, "amount": 325000.00}
  ]
}
```

## Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `current_invoice` | object | `id` and `raw_text` of the invoice to process |
| `invoices_remaining` | int | Invoices left in the episode |
| `invoices_processed` | int | Invoices completed so far |
| `current_score` | float | Running average reward |
| `task_name` | string | Active task |
| `done` | bool | Whether the episode is finished |
| `last_action_error` | string | Error from previous step, if any |

## Tasks

| Task | Difficulty | Invoices | Graded Fields | Invoice Types |
|------|-----------|----------|---------------|---------------|
| `basic_extraction` | Easy | 5 | vendor, invoice #, date, total | Clean Indian + US invoices |
| `detailed_extraction` | Medium | 8 | + currency, tax, subtotal, line items | Indian GST + international |
| `full_extraction` | Hard | 12 | + discount, due date, payment terms, line items | All including OCR noise, credit notes |

## Reward Function

Each step returns a reward in [0.0, 1.0]:

**Field scoring** (60% weight when line items graded, 100% otherwise):
- String fields: 1.0 exact, 0.7 containment, 0.5 token overlap ≥60%
- Date fields: 1.0 correct date (any input format), 0.0 otherwise
- Amounts: 1.0 exact (±₹0.01), 0.8 within 1%, 0.4 within 5%
- Currency: 1.0 exact match

**Line items** (40% weight when graded): best-match pairing on description + amount.

**Penalties**: −0.2 for completely empty submissions.

## Setup & Usage

### Docker (recommended)

```bash
docker build -t invoice-env .
docker run -p 7860:7860 invoice-env
```

### Local

```bash
pip install -r requirements.txt
python server.py
```

### Running Inference

```bash
export HF_TOKEN=your_token_here
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export ENV_URL=http://localhost:7860

python inference.py
```

## API Endpoints

| Method | Path | Body | Description |
|--------|------|------|-------------|
| `GET` | `/` | — | Health check |
| `POST` | `/reset` | `{"task": "basic_extraction", "seed": 42}` | Reset environment |
| `POST` | `/step` | `{"task": "...", "seed": 42, "action": {...}}` | Submit extraction |
| `POST` | `/state` | `{"task": "...", "seed": 42}` | Get current state |

## Baseline Scores

Using Qwen2.5-72B-Instruct:

| Task | Expected Score | Notes |
|------|---------------|-------|
| `basic_extraction` | ~0.80–0.95 | Clean invoices, 4 simple fields |
| `detailed_extraction` | ~0.60–0.80 | Indian GST + international, line items |
| `full_extraction` | ~0.45–0.65 | OCR noise, credit notes, lakh notation |

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `HF_TOKEN` | **Yes** | *(none)* | HuggingFace / API key |
| `API_BASE_URL` | No | `https://router.huggingface.co/v1` | LLM endpoint |
| `MODEL_NAME` | No | `Qwen/Qwen2.5-72B-Instruct` | Model identifier |
| `LOCAL_IMAGE_NAME` | No | *(none)* | Docker image name (if using `from_docker_image()`) |
| `ENV_URL` | No | `http://localhost:7860` | Environment server URL |

## Pre-Submission Checklist

- [x] `inference.py` follows the sample script structure strictly
- [x] `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN` defined with correct defaults (only `API_BASE_URL` and `MODEL_NAME` have defaults)
- [x] `LOCAL_IMAGE_NAME` included as optional
- [x] All LLM calls use `from openai import OpenAI` client
- [x] Stdout logs follow `[START]`/`[STEP]`/`[END]` format exactly
- [x] Each task returns score in [0, 1]
- [x] `openenv.yaml` with typed models, 3 tasks, graders
- [x] `Dockerfile` builds and runs on port 7860
- [x] README with environment description, action/observation spaces, setup instructions

## License

MIT
