"""FastAPI server exposing the Invoice Extraction environment via HTTP."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from invoice_env import InvoiceExtractionEnv

app = FastAPI(title="Invoice Extraction OpenEnv", version="1.0.0")

envs: dict[str, InvoiceExtractionEnv] = {}


def _clamp_reward(result: dict) -> dict:
    """Ensure reward in any response is strictly within (0, 1)."""
    if "reward" in result:
        r = result["reward"]
        try:
            r = float(r)
        except (TypeError, ValueError):
            r = 0.5
        result["reward"] = round(min(0.9999, max(0.0001, r)), 4)
    return result


@app.get("/")
async def root():
    return {"status": "ok", "environment": "invoice-extraction", "version": "1.0.0"}


@app.post("/reset")
async def reset(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    task = body.get("task", "basic_extraction")
    seed = body.get("seed", 42)
    key = f"{task}_{seed}"
    env = InvoiceExtractionEnv(task=task, seed=seed)
    envs[key] = env
    result = env.reset()
    return JSONResponse(content=_clamp_reward(result))


@app.post("/step")
async def step(request: Request):
    body = await request.json()
    task = body.get("task", "basic_extraction")
    seed = body.get("seed", 42)
    action = body.get("action", {})
    key = f"{task}_{seed}"
    env = envs.get(key)
    if env is None:
        env = InvoiceExtractionEnv(task=task, seed=seed)
        env.reset()
        envs[key] = env
    result = env.step(action)
    return JSONResponse(content=_clamp_reward(result))


@app.post("/state")
async def state(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    task = body.get("task", "basic_extraction")
    seed = body.get("seed", 42)
    key = f"{task}_{seed}"
    env = envs.get(key)
    if env is None:
        return JSONResponse(content={"error": "No active environment. Call /reset first."})
    return JSONResponse(content=env.state())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)