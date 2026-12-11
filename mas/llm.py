"""LLM client: Google Gemini over REST, with throttling, retries, a disk cache and
token accounting. Also a MockLLM so the whole pipeline can be tested offline.

Every agent in the system talks to the model only through `LLM.generate`, which
returns an `LLMResponse` carrying the text and the token counts for that call.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import requests

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
REPO_ROOT = Path(__file__).resolve().parent.parent


class DailyQuotaExceeded(RuntimeError):
    """Raised when Gemini says the per-day free quota is used up.
    The run stops cleanly; everything finished so far is cached, so rerunning
    the same command later (after the daily reset) resumes where it stopped."""


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0      # visible answer tokens
    thought_tokens: int = 0     # hidden "thinking" tokens, if the model uses any
    total_tokens: int = 0
    cached: bool = False        # True if served from the local cache (no API call)
    model_version: str = ""

    def to_dict(self):
        return asdict(self)


def load_api_key() -> str | None:
    """Key lookup order: GEMINI_API_KEY env var, then GEMINI_KEY_FILE (a file that
    contains only the key), then a `.env` file in the repo root. The key is never
    written anywhere by this code and `.env` is in .gitignore."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key.strip()
    kf = os.environ.get("GEMINI_KEY_FILE")
    if kf and Path(kf).expanduser().exists():
        return Path(kf).expanduser().read_text().strip()
    env = REPO_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


class RateLimiter:
    """Simple thread-safe limiter: at most `rpm` requests in any 60 s window."""

    def __init__(self, rpm: float):
        self.rpm = rpm
        self.lock = threading.Lock()
        self.times: list[float] = []

    def wait(self):
        while True:
            with self.lock:
                now = time.time()
                self.times = [t for t in self.times if now - t < 60.0]
                if len(self.times) < self.rpm:
                    self.times.append(now)
                    return
                sleep_for = 60.0 - (now - self.times[0]) + 0.05
            time.sleep(max(sleep_for, 0.05))


class Cache:
    """SQLite cache keyed by a hash of (model, settings, prompts, agent tag).
    Makes runs resumable and lets solve.py replay results without API calls."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self.db.commit()

    def get(self, k):
        with self.lock:
            row = self.db.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k, v):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (k, json.dumps(v)))
            self.db.commit()


class LLM:
    """Base class. Subclasses implement `_call`."""

    name = "base"

    def __init__(self, cache_path: Path | None = None, use_cache: bool = True):
        self.cache = Cache(cache_path) if (cache_path and use_cache) else None
        self.stats_lock = threading.Lock()
        self.api_calls = 0      # real calls made in this process (not cache hits)

    def _key(self, system, prompt, temperature, json_mode, tag):
        raw = json.dumps([self.name, self.settings_id(), system, prompt, temperature, json_mode, tag])
        return hashlib.sha256(raw.encode()).hexdigest()

    def settings_id(self) -> str:
        return ""

    def generate(self, prompt: str, system: str = "", temperature: float = 0.3,
                 json_mode: bool = False, tag: str = "") -> LLMResponse:
        k = self._key(system, prompt, temperature, json_mode, tag)
        if self.cache:
            hit = self.cache.get(k)
            if hit:
                r = LLMResponse(**hit)
                r.cached = True
                return r
        r = self._call(prompt, system, temperature, json_mode)
        with self.stats_lock:
            self.api_calls += 1
        if self.cache:
            self.cache.put(k, r.to_dict())
        return r

    def _call(self, prompt, system, temperature, json_mode) -> LLMResponse:
        raise NotImplementedError


class GeminiLLM(LLM):
    name = "gemini"

    def __init__(self, model: str, api_key: str, rpm: float = 8, thinking: str = "auto",
                 max_output_tokens: int = 2048, **kw):
        super().__init__(**kw)
        self.model = model
        self.api_key = api_key
        self.limiter = RateLimiter(rpm)
        self.max_output_tokens = max_output_tokens
        # thinking: "auto" tries to switch hidden thinking off (cheaper, and leaves room
        # for collaboration to matter); "off" never sends a thinking setting.
        self.thinking = thinking
        self._thinking_cfg = None if thinking == "off" else "probe"
        self.session = requests.Session()
        self._probe_lock = threading.Lock()

    def settings_id(self):
        return f"{self.model}|{self.thinking}|{self.max_output_tokens}"

    def _body(self, prompt, system, temperature, json_mode, thinking_cfg):
        gen = {"temperature": temperature, "maxOutputTokens": self.max_output_tokens}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        if thinking_cfg:
            gen["thinkingConfig"] = thinking_cfg
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    def _post(self, body):
        url = f"{API_ROOT}/models/{self.model}:generateContent"
        return self.session.post(url, json=body, timeout=120,
                                 headers={"x-goog-api-key": self.api_key})

    def _probe_thinking(self, prompt, system, temperature, json_mode):
        """Different Gemini generations accept different thinking settings. Try the
        lowest setting each accepts and remember the first one that works."""
        for cfg in ({"thinkingLevel": "minimal"}, {"thinkingBudget": 0}, {"thinkingLevel": "low"}, None):
            self.limiter.wait()
            resp = self._post(self._body(prompt, system, temperature, json_mode, cfg))
            if resp.status_code == 400 and "thinking" in resp.text.lower():
                continue
            self._thinking_cfg = cfg
            return resp
        self._thinking_cfg = None
        return None

    def _call(self, prompt, system, temperature, json_mode):
        attempt = 0
        while True:
            attempt += 1
            resp = None
            if self._thinking_cfg == "probe":
                with self._probe_lock:
                    if self._thinking_cfg == "probe":
                        resp = self._probe_thinking(prompt, system, temperature, json_mode)
            if resp is None:
                self.limiter.wait()
                try:
                    resp = self._post(self._body(prompt, system, temperature, json_mode, self._thinking_cfg))
                except requests.RequestException as e:
                    if attempt > 6:
                        raise
                    time.sleep(min(2 ** attempt, 60))
                    continue
            if resp is not None and resp.status_code == 200:
                return self._parse(resp.json())
            status = resp.status_code if resp is not None else -1
            text = resp.text if resp is not None else ""
            if status == 429:
                if "PerDay" in text or "per_day" in text.lower():
                    raise DailyQuotaExceeded(text[:500])
                m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', text)
                delay = float(m.group(1)) + 1 if m else min(10 * attempt, 90)
                print(f"  [rate limited] waiting {delay:.0f}s ...", flush=True)
                time.sleep(delay)
                continue
            if status in (500, 502, 503, 504) and attempt <= 6:
                time.sleep(min(5 * attempt, 60))
                continue
            raise RuntimeError(f"Gemini API error {status}: {text[:800]}")

    @staticmethod
    def _parse(data) -> LLMResponse:
        usage = data.get("usageMetadata", {})
        text = ""
        for cand in data.get("candidates", [])[:1]:
            for part in cand.get("content", {}).get("parts", []):
                if not part.get("thought"):
                    text += part.get("text", "")
        return LLMResponse(
            text=text,
            prompt_tokens=usage.get("promptTokenCount", 0),
            output_tokens=usage.get("candidatesTokenCount", 0),
            thought_tokens=usage.get("thoughtsTokenCount", 0),
            total_tokens=usage.get("totalTokenCount", 0),
            model_version=data.get("modelVersion", ""),
        )


def list_models(api_key: str) -> list[str]:
    r = requests.get(f"{API_ROOT}/models", headers={"x-goog-api-key": api_key},
                     params={"pageSize": 1000}, timeout=60)
    r.raise_for_status()
    return [m["name"].removeprefix("models/") for m in r.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])]


class MockLLM(LLM):
    """Offline stand-in used to test the pipeline. It looks up the gold answer of the
    problem in the prompt and answers correctly with probability `p_correct`."""

    name = "mock"

    def __init__(self, problems, p_correct=0.75, seed=0, **kw):
        super().__init__(**kw)
        self.gold = {p["question"]: p["answer"] for p in problems}
        self.p = p_correct
        self.rng = random.Random(seed)
        self.lock = threading.Lock()

    def _find(self, prompt):
        for q, a in self.gold.items():
            if q in prompt:
                return float(a)
        return 0.0

    def _call(self, prompt, system, temperature, json_mode):
        g = self._find(prompt)
        with self.lock:
            ok = self.rng.random() < self.p
            wrong = g + self.rng.choice([-10, -2, -1, 1, 2, 5, 10])
        fmt = lambda x: str(int(x)) if float(x).is_integer() else str(x)
        if json_mode and "verdicts" in prompt:
            labels = re.findall(r"### Solution ([A-Z])", prompt)
            v = [{"solution": l, "verdict": "CORRECT" if self.rng.random() < 0.7 else "INCORRECT",
                  "first_error": "step 2 mis-multiplies" } for l in labels]
            return LLMResponse(text=json.dumps({"verdicts": v}), prompt_tokens=len(prompt) // 4,
                               output_tokens=60, total_tokens=len(prompt) // 4 + 60)
        if json_mode and "choice" in prompt:
            labels = re.findall(r"### Candidate ([A-Z])", prompt) or ["A"]
            return LLMResponse(text=json.dumps({"choice": labels[0], "reason": "mock"}),
                               prompt_tokens=len(prompt) // 4, output_tokens=20,
                               total_tokens=len(prompt) // 4 + 20)
        ans = g if ok else wrong
        text = f"Step 1: mock reasoning.\nStep 2: more mock reasoning.\n#### {fmt(ans)}"
        return LLMResponse(text=text, prompt_tokens=len(prompt) // 4, output_tokens=40,
                           total_tokens=len(prompt) // 4 + 40)
