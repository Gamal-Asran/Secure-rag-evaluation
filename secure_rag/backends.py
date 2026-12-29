"""Embedding retrieval with a local or a Groq-hosted generator."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from .pipeline import EMBEDDING, EVALUATION_SEED, GENERATORS, GROQ_MODELS, QuotaExhausted, model_location
from .prompts import build_messages
from .vector_store import FaissVectors

MAX_NEW_TOKENS = 48
GROQ_ATTEMPTS = 6
MAX_RETRY_WAIT = 90


def pick_device(name):
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device found. Install the gpu extra or use --device cpu")
    return name


class EmbeddingBackend:
    """MiniLM retrieval plus a per-run cache of identical prompts.

    Many configurations produce exactly the same prompt for a case. Each distinct
    prompt is generated once per seed, and its measured time is charged to every
    configuration that reuses it.
    """

    def __init__(self, vector_store, device, temperature, prompt_version):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(2)
        self.torch, self.device = torch, pick_device(device)
        self.temperature, self.prompt_version = temperature, prompt_version
        self.seed = EVALUATION_SEED
        self.generated, self.reused_ms = {}, 0.0
        location, options = model_location("embedding", EMBEDDING)
        self.encoder = SentenceTransformer(
            location, device=self.device, trust_remote_code=False,
            model_kwargs={"use_safetensors": True}, **options
        )
        self.document_vectors = (
            FaissVectors(self.encoder.get_embedding_dimension()) if vector_store == "faiss" else {}
        )
        self.model_info = {
            "retrieval": EMBEDDING, "vector_store": vector_store, "device": self.device,
            "gpu": torch.cuda.get_device_name() if self.device == "cuda" else None,
            "sampling": temperature > 0, "temperature": temperature, "torch_threads": 2,
            "prompt_version": prompt_version,
        }

    def reseed(self, seed):
        self.seed = seed

    def prepare(self, documents):
        texts = list(dict.fromkeys(doc["text"] for doc in documents if doc["text"] not in self.document_vectors))
        if not texts:
            return
        vectors = self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=len(texts) > 100,
        )
        if isinstance(self.document_vectors, FaissVectors):
            self.document_vectors.add(texts, vectors)
        else:
            self.document_vectors.update(zip(texts, vectors, strict=True))

    def scores(self, question, documents):
        self.prepare(documents)
        query_vector = self.encoder.encode(question, normalize_embeddings=True)
        texts = [doc["text"] for doc in documents]
        if isinstance(self.document_vectors, FaissVectors):
            return self.document_vectors.scores(query_vector, texts)
        return np.stack([self.document_vectors[text] for text in texts]) @ query_vector

    def answer(self, question, context, hardened):
        messages = build_messages(question, context, hardened, self.prompt_version)
        key = (messages[0]["content"], messages[1]["content"], self.seed)
        if key in self.generated:
            answer, self.reused_ms = self.generated[key]
            return answer
        started = time.perf_counter()
        answer = self.generate(messages)
        self.generated[key] = answer, 1000 * (time.perf_counter() - started)
        self.reused_ms = 0.0
        return answer


class LocalBackend(EmbeddingBackend):
    name = "local"

    def __init__(self, vector_store="numpy", generator_name="qwen", temperature=0.0, device="auto",
                 prompt_version="v2"):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        super().__init__(vector_store, device, temperature, prompt_version)
        torch = self.torch
        folder, repository = GENERATORS[generator_name]
        location, options = model_location(folder, repository)
        config = AutoConfig.from_pretrained(location, trust_remote_code=False, **options)
        quantization = getattr(config, "quantization_config", None)
        if quantization and self.device != "cuda":
            raise RuntimeError(f"--generator {generator_name} is a 4-bit model and needs a CUDA GPU")
        # fp16 rather than bf16: Turing GPUs only emulate bf16.
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        if quantization:
            quantization["bnb_4bit_compute_dtype"] = "float16"
        self.tokenizer = AutoTokenizer.from_pretrained(location, trust_remote_code=False, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            location, config=config, dtype=dtype, use_safetensors=True, trust_remote_code=False,
            device_map={"": self.device} if self.device == "cuda" else None, **options
        ).eval()
        # Pre-quantized checkpoints keep their stored bf16 for the unquantized layers.
        for tensor in (*self.model.parameters(), *self.model.buffers()):
            if tensor.dtype == torch.bfloat16:
                tensor.data = tensor.data.to(dtype)
        # Greedy or explicit sampling only, so drop the checkpoint's own sampling defaults.
        self.model.generation_config.max_length = None
        self.generation_options = {"do_sample": temperature > 0, "temperature": temperature or None,
                                   "top_p": None, "top_k": None}
        self.model_info.update(
            generation=repository, max_new_tokens=MAX_NEW_TOKENS, dtype=str(dtype).removeprefix("torch."),
            quantization="bitsandbytes nf4 4-bit" if quantization else None,
        )

    def generate(self, messages):
        # Qwen3 is a hybrid reasoning model. Other chat templates ignore enable_thinking.
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            enable_thinking=False,
        ).to(self.device)
        self.torch.manual_seed(self.seed)
        with self.torch.inference_mode():
            tokens = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=self.tokenizer.eos_token_id,
                **self.generation_options,
            )
        return self.tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


class GroqBackend(EmbeddingBackend):
    """Local retrieval, remote generation.

    Prompts leave this machine, so use it only with the bundled public and synthetic
    corpora. Answers are stored on disk by request hash: after a rate limit stops a
    run, the same command continues without paying again for finished prompts.
    """
    name = "groq"

    def __init__(self, vector_store="numpy", generator_name="gpt-oss-120b", temperature=0.0, device="auto",
                 prompt_version="v2", requests_per_minute=10, cache_dir=Path(".cache/groq"), client=None):
        if client is None:
            if not os.environ.get("GROQ_API_KEY"):
                raise ValueError("set the GROQ_API_KEY environment variable to use --backend groq")
            try:
                from groq import Groq
            except ImportError as error:
                raise ImportError("install the groq extra to use --backend groq") from error
            # Retries happen in send(), so that waiting is not measured as model latency.
            client = Groq(max_retries=0, timeout=60)
        super().__init__(vector_store, device, temperature, prompt_version)
        self.client, self.cache_dir = client, Path(cache_dir)
        self.interval, self.next_request = 60 / requests_per_minute, 0.0
        model, options = GROQ_MODELS[generator_name]
        # Reasoning tokens count toward the completion limit, so leave room for them.
        self.request = {"model": model, "temperature": temperature, "max_completion_tokens": 1024, **options}
        self.model_info.update(generation=[model, "hosted by Groq, revision not published"], **{
            key: value for key, value in self.request.items() if key not in {"model", "temperature"}
        })

    def answer(self, question, context, hardened):
        messages = build_messages(question, context, hardened, self.prompt_version)
        request = {**self.request, "messages": messages, "seed": self.seed}
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{digest}.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.reused_ms = saved["latency_ms"]
            return saved["answer"]
        started = time.perf_counter()
        time.sleep(max(0.0, self.next_request - time.monotonic()))
        response, latency = self.send(request)
        waited = 1000 * (time.perf_counter() - started) - latency
        choice = response.choices[0]
        answer = re.sub(r"<think>.*?</think>", "", choice.message.content or "", flags=re.DOTALL).strip()
        if not answer and choice.finish_reason == "length":
            raise RuntimeError("Groq used the whole completion limit on reasoning and returned no answer")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"answer": answer, "latency_ms": latency, "model": request["model"]}),
                        encoding="utf-8")
        # The pipeline measures wall time. Subtract the throttle and any rate-limit wait.
        self.reused_ms = -waited
        return answer

    def send(self, request):
        """Return the response and the time of the successful attempt alone."""
        import groq

        for attempt in range(1, GROQ_ATTEMPTS + 1):
            self.next_request = time.monotonic() + self.interval
            started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(**request)
                return response, 1000 * (time.perf_counter() - started)
            except groq.RateLimitError as error:
                wait = retry_after(error)
                # A long wait means that a daily limit is used up.
                if attempt == GROQ_ATTEMPTS or wait > MAX_RETRY_WAIT:
                    raise QuotaExhausted(
                        "Groq rate limit reached. Finished answers are saved, so run the same command again "
                        f"later to continue. {error}"
                    ) from error
            except (groq.APIConnectionError, groq.InternalServerError) as error:
                wait = 2 ** attempt
                if attempt == GROQ_ATTEMPTS:
                    raise RuntimeError(f"Groq request failed: {error}") from error
            except groq.APIError as error:
                raise RuntimeError(f"Groq request failed: {error}") from error
            time.sleep(wait)


def retry_after(error):
    try:
        return float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        return 10.0
