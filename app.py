import json
import os
import random
from collections import Counter
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import threading
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"

# Global model and tokenizer
model = None
tokenizer = None

# Game state
game_state = {
    "mode": "random",  # random, mimic, or pattern
    "last_user_choice": None,
    "game_history": [],  # List of user choices
    "pattern_data": None,  # Loaded pattern data
}

# System prompt (editable)
system_prompt = "You are a friendly Rock-Paper-Scissors AI coach.\nGive concise, practical advice and reasoning in 1-2 sentences."


def load_model_and_tokenizer():
    """Load model once at startup."""
    global model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # Ensure open-end generation without padding warnings
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    use_cuda = torch.cuda.is_available()
    use_4bit = use_cuda
    quant_cfg = BitsAndBytesConfig(load_in_4bit=True) if use_4bit else None
    dtype = torch.float32 if not use_4bit else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        dtype=dtype,
        quantization_config=quant_cfg,
    )
    # Keep model config consistent with tokenizer ids
    try:
        model.config.pad_token_id = tokenizer.pad_token_id
        if getattr(model.config, "eos_token_id", None) is None:
            model.config.eos_token_id = tokenizer.eos_token_id
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    load_model_and_tokenizer()
    print("Model loaded.")
    yield
    print("Shutting down.")


app = FastAPI(lifespan=lifespan)


class GameRequest(BaseModel):
    user_choice: str


class ModeRequest(BaseModel):
    mode: str  # random, mimic, or pattern


class ChatMessage(BaseModel):
    role: str  # 'user' or 'assistant'
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] | None = None
    temperature: float = 0.7
    top_p: float = 0.9
    max_new_tokens: int = 128
    repetition_penalty: float = 1.1
    preset: str | None = None  # 'coach', 'explain', 'pattern'
    top_k: int | None = None
    stop: list[str] | None = None
    system: str | None = None  # Override system prompt


def get_random_choice() -> str:
    """Return a random choice."""
    return random.choice(["rock", "paper", "scissors"])


def get_mimic_choice() -> str:
    """Mimic the user's last choice."""
    if game_state["last_user_choice"]:
        return game_state["last_user_choice"]
    return get_random_choice()


def get_pattern_choice() -> str:
    """Use pattern data to predict and counter user's next move."""
    if not game_state["pattern_data"]:
        return get_random_choice()

    # Analyze recent history to predict next move
    if len(game_state["game_history"]) < 2:
        return get_random_choice()

    # Look at what typically comes after the last two choices
    recent = tuple(game_state["game_history"][-2:])
    predictions = game_state["pattern_data"].get(str(recent), {})

    if not predictions:
        return get_random_choice()

    # Find the most common next choice and counter it
    next_choice = max(predictions, key=predictions.get)
    counters = {"rock": "paper", "paper": "scissors", "scissors": "rock"}
    return counters.get(next_choice, get_random_choice())


def get_ai_choice() -> str:
    """Get AI choice based on current mode."""
    if game_state["mode"] == "mimic":
        return get_mimic_choice()
    elif game_state["mode"] == "pattern":
        return get_pattern_choice()
    else:  # random
        return get_random_choice()


def determine_winner(user: str, ai: str) -> str:
    """Determine Rock Paper Scissors winner."""
    if user == ai:
        return "tie"
    if (user == "rock" and ai == "scissors") or \
       (user == "paper" and ai == "rock") or \
       (user == "scissors" and ai == "paper"):
        return "user"
    return "ai"


@app.post("/api/play")
async def play(request: GameRequest) -> JSONResponse:
    """Play one round of Rock Paper Scissors."""
    user_choice = request.user_choice.lower()
    if user_choice not in ["rock", "paper", "scissors"]:
        return JSONResponse({"error": "Invalid choice"}, status_code=400)

    # Store user choice for mimic mode
    game_state["last_user_choice"] = user_choice
    game_state["game_history"].append(user_choice)

    ai_choice = get_ai_choice()
    result = determine_winner(user_choice, ai_choice)

    return JSONResponse({
        "user_choice": user_choice,
        "ai_choice": ai_choice,
        "result": result,
        "mode": game_state["mode"],
    })


@app.post("/api/set-mode")
async def set_mode(request: ModeRequest) -> JSONResponse:
    """Change AI mode: random, mimic, or pattern."""
    if request.mode not in ["random", "mimic", "pattern"]:
        return JSONResponse({"error": "Invalid mode"}, status_code=400)
    game_state["mode"] = request.mode
    return JSONResponse({"mode": game_state["mode"], "message": f"Mode changed to {request.mode}"})


@app.post("/api/upload-data")
async def upload_data(file: UploadFile = File(...)) -> JSONResponse:
    """Upload JSON file with pattern data from hundreds of games."""
    try:
        contents = await file.read()
        data = json.loads(contents)
        game_state["pattern_data"] = data
        game_state["mode"] = "pattern"
        return JSONResponse({
            "message": f"Pattern data loaded. Found {len(data)} patterns.",
            "mode": "pattern"
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.get("/api/stats")
async def get_stats() -> JSONResponse:
    """Get current game stats."""
    return JSONResponse({
        "mode": game_state["mode"],
        "games_played": len(game_state["game_history"]),
        "has_pattern_data": game_state["pattern_data"] is not None,
    })


def build_chat_prompt(history: list[ChatMessage] | None, user_message: str, preset: str | None, sys_override: str | None = None) -> str:
    """Construct a simple prompt with optional few-shot examples and game context."""
    recent = game_state["game_history"][-5:]
    if sys_override:
        base_system = sys_override
    else:
        base_system = system_prompt
    system = (
        base_system + "\n"
        f"Current mode: {game_state['mode']}. Games played: {len(game_state['game_history'])}.\n"
        f"Recent user moves: {recent}."
    )

    examples = ""
    if preset == "coach":
        examples = (
            "\nUser: I keep losing to scissors. What should I do?\n"
            "Assistant: Play rock more often and vary timing—predictability is punished.\n"
            "User: I won twice with paper—what next?\n"
            "Assistant: Opponents may switch to scissors; counter with rock, but stay unpredictable.\n"
        )
    elif preset == "explain":
        examples = (
            "\nUser: Why did AI pick paper after my rock?\n"
            "Assistant: Paper beats rock; the AI predicted you might repeat rock and countered it.\n"
        )
    elif preset == "pattern":
        examples = (
            "\nUser: Analyze my last three moves: rock, paper, rock.\n"
            "Assistant: You alternate; opponents often answer with scissors next—play rock to counter.\n"
        )

    transcript = ""
    if history:
        for m in history:
            role = "User" if m.role == "user" else "Assistant"
            transcript += f"\n{role}: {m.content}"

    prompt = system + examples + transcript + f"\nUser: {user_message}\nAssistant:"
    return prompt


@app.post("/api/chat")
async def chat(req: ChatRequest) -> JSONResponse:
    """Simple chat endpoint using the loaded model with adjustable parameters."""
    try:
        prompt = build_chat_prompt(req.history or [], req.message, req.preset)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        pad_id = tokenizer.eos_token_id or tokenizer.pad_token_id
        do_sample = req.temperature > 0

        output_ids = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=do_sample,
            temperature=max(0.0, min(2.0, req.temperature)),
            top_p=max(0.0, min(1.0, req.top_p)),
            top_k=req.top_k if req.top_k is not None else 50,
            repetition_penalty=req.repetition_penalty,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Extract assistant reply after the last "Assistant:" marker
        reply = text.split("Assistant:")[-1].strip()
        # Apply stop sequences truncation if provided
        if req.stop:
            cut = len(reply)
            for s in req.stop:
                idx = reply.find(s)
                if idx != -1:
                    cut = min(cut, idx)
            reply = reply[:cut].strip()
        return JSONResponse({"reply": reply})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/chat-stream")
async def chat_stream(req: ChatRequest):
    """Stream assistant reply tokens for an interactive feel."""
    try:
        from transformers import TextIteratorStreamer

        prompt = build_chat_prompt(req.history or [], req.message, req.preset, req.system)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        pad_id = tokenizer.eos_token_id or tokenizer.pad_token_id
        do_sample = req.temperature > 0

        streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True, timeout=10.0)

        def generate_thread():
            model.generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                do_sample=do_sample,
                temperature=max(0.0, min(2.0, req.temperature)),
                top_p=max(0.0, min(1.0, req.top_p)),
                top_k=req.top_k if req.top_k is not None else 50,
                repetition_penalty=req.repetition_penalty,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
                streamer=streamer,
            )

        thread = threading.Thread(target=generate_thread)
        thread.start()

        def token_gen():
            buffer = ""
            for chunk in streamer:
                # Apply stop truncation if provided
                if req.stop:
                    buffer += chunk
                    cut = len(buffer)
                    for s in req.stop:
                        idx = buffer.find(s)
                        if idx != -1:
                            cut = min(cut, idx)
                    out = buffer[:cut]
                    # Stop streaming once we cut
                    yield out
                    break
                else:
                    yield chunk

        return StreamingResponse(token_gen(), media_type="text/plain")
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/system-prompt")
async def get_system_prompt() -> JSONResponse:
    """Get the current system prompt."""
    return JSONResponse({"system_prompt": system_prompt})


class SystemPromptRequest(BaseModel):
    system_prompt: str


@app.post("/api/system-prompt")
async def set_system_prompt(req: SystemPromptRequest) -> JSONResponse:
    """Update the system prompt globally."""
    global system_prompt
    system_prompt = req.system_prompt
    return JSONResponse({"system_prompt": system_prompt, "message": "System prompt updated."})


@app.get("/")
async def serve_index():
    """Serve the main HTML page."""
    return FileResponse("index.html", media_type="text/html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
