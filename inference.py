"""
inference.py — Baseline agent for the Invoice Extraction OpenEnv environment.

Runs all 3 tasks (basic_extraction, detailed_extraction, full_extraction)
against the environment server and emits mandatory [START]/[STEP]/[END] logs.
"""

import json
import os
import textwrap
from typing import List, Optional

import requests
from openai import OpenAI

# ── Environment variables (per checklist) ────────────────────────────────────
# Defaults set ONLY for API_BASE_URL and MODEL_NAME. NOT for HF_TOKEN.

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")

# Optional — if you use from_docker_image():
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

# Derived
API_KEY = HF_TOKEN or os.getenv("API_KEY")
ENV_URL = os.getenv("ENV_URL", "http://localhost:7860")
BENCHMARK = "invoice-extraction"
SEED = 42

TASKS = [
    {"name": "basic_extraction", "max_steps": 5},
    {"name": "detailed_extraction", "max_steps": 8},
    {"name": "full_extraction", "max_steps": 12},
]

# ── System Prompts ───────────────────────────────────────────────────────────

SYSTEM_PROMPTS = {
    "basic_extraction": textwrap.dedent("""\
        You are an invoice data extraction agent. Given raw invoice text, extract:
        - vendor_name: The company/person who issued the invoice
        - invoice_number: The invoice ID/reference number (without any prefix like "Invoice No:")
        - date: The invoice date in YYYY-MM-DD format
        - total_amount: The final total amount as a number (no currency symbols, no commas)

        Respond with ONLY a JSON object, no markdown fences, no explanation:
        {"vendor_name": "...", "invoice_number": "...", "date": "YYYY-MM-DD", "total_amount": 0.00}
    """),
    "detailed_extraction": textwrap.dedent("""\
        You are an invoice data extraction agent. Given raw invoice text, extract:
        - vendor_name: The company/person who issued the invoice
        - invoice_number: The invoice ID/reference number
        - date: The invoice date in YYYY-MM-DD format
        - total_amount: The final total/grand total amount as a number
        - currency: 3-letter currency code (INR, USD, EUR, GBP, JPY, MXN, AUD, etc.)
        - tax_amount: Total tax (GST/CGST+SGST/IGST/VAT) as a number (0 if none)
        - subtotal: Subtotal before tax and discounts
        - line_items: Array of items, each with "description", "quantity", "unit_price", "amount"

        For Indian invoices, if both CGST and SGST are listed, sum them for tax_amount.
        Respond with ONLY a JSON object, no markdown fences:
        {
          "vendor_name": "...", "invoice_number": "...", "date": "YYYY-MM-DD",
          "total_amount": 0.00, "currency": "INR", "tax_amount": 0.00, "subtotal": 0.00,
          "line_items": [{"description": "...", "quantity": 1, "unit_price": 0.00, "amount": 0.00}]
        }
    """),
    "full_extraction": textwrap.dedent("""\
        You are an expert invoice data extraction agent. Given raw invoice text (which may be
        poorly formatted, multilingual, or contain OCR artifacts), extract ALL fields:
        - vendor_name: The company/person who issued the invoice
        - invoice_number: The invoice ID/reference number (clean up OCR errors like l/1 confusion)
        - date: The invoice/issue date in YYYY-MM-DD format
        - total_amount: The final total amount as a number
        - currency: 3-letter currency code (INR, USD, EUR, GBP, JPY, MXN, AUD, etc.)
        - tax_amount: Total tax amount as a number (sum CGST+SGST for Indian invoices; 0.0 if exempt)
        - subtotal: Subtotal before tax and discounts (gross subtotal if available)
        - discount: Total discount amount as a positive number (0.0 if none)
        - due_date: Payment due date in YYYY-MM-DD format (empty string if not stated)
        - payment_terms: Payment terms (e.g., "Net 30", "Due on receipt", etc.)
        - line_items: Array of items with "description", "quantity", "unit_price", "amount"

        For Indian lakh/crore notation: 1,00,000 = 100000, 1,00,00,000 = 10000000.
        Respond with ONLY a valid JSON object. No markdown fences, no explanation.
    """),
}


# ── Mandatory Logging ────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_model_json(text: str) -> dict:
    """Extract JSON from model response, handling markdown fences and preamble."""
    text = text.strip()
    if "```" in text:
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    return {}


def truncate_action(action_data: dict, max_len: int = 120) -> str:
    """Create a short action string for logging."""
    summary = {k: v for k, v in action_data.items() if k != "line_items"}
    n_items = len(action_data.get("line_items", []))
    if n_items:
        summary["line_items_count"] = n_items
    s = json.dumps(summary, ensure_ascii=False)
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


# ── Task Runner ──────────────────────────────────────────────────────────────

def run_task(task_name: str, max_steps: int) -> float:
    """Run a single task and return the score."""
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Reset
        resp = requests.post(f"{ENV_URL}/reset", json={"task": task_name, "seed": SEED}, timeout=30)
        result = resp.json()
        obs = result["observation"]

        for step in range(1, max_steps + 1):
            if obs.get("done", False):
                break

            invoice = obs.get("current_invoice", {})
            if not invoice:
                break

            raw_text = invoice.get("raw_text", "")
            user_prompt = f"Extract data from this invoice:\n\n{raw_text}"

            # Call LLM via OpenAI client
            try:
                completion = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPTS[task_name]},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=800,
                )
                model_text = (completion.choices[0].message.content or "").strip()
                action_data = parse_model_json(model_text)
            except Exception as exc:
                print(f"[DEBUG] Model error: {exc}", flush=True)
                action_data = {}

            # Ensure numeric fields
            for field in ["total_amount", "tax_amount", "subtotal", "discount"]:
                if field in action_data and action_data[field] is not None:
                    try:
                        action_data[field] = float(action_data[field])
                    except (TypeError, ValueError):
                        action_data[field] = None

            # Defaults for missing fields
            action_data.setdefault("vendor_name", "")
            action_data.setdefault("invoice_number", "")
            action_data.setdefault("date", "")
            action_data.setdefault("total_amount", None)
            action_data.setdefault("currency", "")
            action_data.setdefault("tax_amount", None)
            action_data.setdefault("subtotal", None)
            action_data.setdefault("discount", None)
            action_data.setdefault("due_date", "")
            action_data.setdefault("payment_terms", "")
            action_data.setdefault("line_items", [])

            # Step environment
            resp = requests.post(
                f"{ENV_URL}/step",
                json={"task": task_name, "seed": SEED, "action": action_data},
                timeout=30,
            )
            result = resp.json()
            obs = result["observation"]
            reward = result.get("reward", 0.0)
            done = result.get("done", False)
            error = obs.get("last_action_error")

            rewards.append(reward)
            steps_taken = step

            log_step(
                step=step,
                action=truncate_action(action_data),
                reward=reward,
                done=done,
                error=error,
            )

            if done:
                break

        # Score = average reward across steps, clamped strictly within (0, 1)
        score = sum(rewards) / len(rewards) if rewards else 0.001
        score = min(max(score, 0.001), 0.999)
        success = score >= 0.3

    except Exception as exc:
        print(f"[DEBUG] Task error: {exc}", flush=True)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"[INFO] Running Invoice Extraction baseline against {ENV_URL}", flush=True)
    print(f"[INFO] Model: {MODEL_NAME}", flush=True)

    scores = {}
    for task in TASKS:
        s = run_task(task["name"], task["max_steps"])
        scores[task["name"]] = s
        print(f"[INFO] Task {task['name']}: score={s:.3f}", flush=True)

    print(
        f"\n[SUMMARY] Scores: {json.dumps({k: round(v, 3) for k, v in scores.items()})}",
        flush=True,
    )


if __name__ == "__main__":
    main()