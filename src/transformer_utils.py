"""
Hilfsfunktionen für:
1) Textgenerierung mit vorhandenen n-Gramm-Modellen (Greedy, Sampling, Temperature)
2) Mini-Fine-Tuning und Generierung mit Hugging Face Transformer-Modellen
"""

from __future__ import annotations

import random
import math
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Sequence
import torch

from config import MODELS_DIR


# ---------------------------------------------------------------------
# N-Gramm: Prompt-Mapping und Ausgabe
# ---------------------------------------------------------------------

def map_prompt_to_vocab(prompt_tokens: Sequence[str], vocabulary: set[str]) -> List[str]:
    """Mappt Tokens auf das Vokabular (Unbekanntes wird <UNK>, falls vorhanden)."""
    tokens = list(prompt_tokens)

    if not tokens or tokens[0] != "<s>":
        tokens = ["<s>"] + tokens

    mapped: List[str] = []
    for token in tokens:
        if token in vocabulary:
            mapped.append(token)
        else:
            mapped.append("<UNK>" if "<UNK>" in vocabulary else token)
    return mapped


def detokenize_lemma_tokens(tokens: Sequence[str]) -> str:
    """Einfache Darstellung: entfernt <s>, behält </s> als Endmarker optional."""
    filtered = [t for t in tokens if t != "<s>"]
    text = " ".join(filtered)
    text = (
        text.replace(" .", ".")
            .replace(" ,", ",")
            .replace(" !", "!")
            .replace(" ?", "?")
    )
    return text


def _apply_temperature(probabilities: List[float], temperature: float) -> List[float]:
    if temperature <= 0:
        raise ValueError("temperature muss größer als 0 sein.")
    if temperature == 1.0:
        s = sum(probabilities) or 1.0
        return [p / s for p in probabilities]

    scaled = [p ** (1.0 / temperature) for p in probabilities]
    s = sum(scaled) or 1.0
    return [p / s for p in scaled]


# ---------------------------------------------------------------------
# N-Gramm: Unigram Generierung
# Erwartete Modell-Schnittstelle: probability(word: str) -> float, vocabulary: set[str]
# ---------------------------------------------------------------------

def unigram_generate_greedy(
    model,
    prompt_tokens: Sequence[str],
    max_new_tokens: int = 40,
    stop_token: str = "</s>",
) -> List[str]:
    if not getattr(model, "vocabulary", None):
        raise RuntimeError("UnigramModel scheint nicht trainiert zu sein (vocabulary fehlt).")

    vocab = [w for w in model.vocabulary if w != "<s>"]
    if not vocab:
        raise RuntimeError("Vokabular ist leer.")

    best_word = max(vocab, key=lambda w: model.probability(w))
    out = list(prompt_tokens)

    for _ in range(max_new_tokens):
        out.append(best_word)
        if best_word == stop_token:
            break
    return out


def unigram_generate_sample(
    model,
    prompt_tokens: Sequence[str],
    max_new_tokens: int = 40,
    temperature: float = 1.0,
    stop_token: str = "</s>",
    seed: Optional[int] = None,
) -> List[str]:
    if not getattr(model, "vocabulary", None):
        raise RuntimeError("UnigramModel scheint nicht trainiert zu sein (vocabulary fehlt).")

    rng = random.Random(seed)
    vocab = [w for w in model.vocabulary if w != "<s>"]
    vocab.sort()

    probs = [model.probability(w) for w in vocab]
    probs = _apply_temperature(probs, temperature)

    out = list(prompt_tokens)
    for _ in range(max_new_tokens):
        token = rng.choices(vocab, weights=probs, k=1)[0]
        out.append(token)
        if token == stop_token:
            break
    return out


# ---------------------------------------------------------------------
# N-Gramm: Bigram Generierung
# Erwartete Modell-Schnittstelle: conditional_probability(prev, cur) -> float, vocabulary: set[str]
# ---------------------------------------------------------------------

def _bigram_candidates(model, previous_token: str) -> List[str]:
    """
    Kandidatenmenge:
    - bevorzugt beobachtete Folgetokens aus bigram_counts
    - sonst fallback: </s> und <UNK> (falls vorhanden), sonst gesamtes Vokabular ohne <s>
    """
    candidates = set()
    bigram_counts = getattr(model, "bigram_counts", None)

    if bigram_counts:
        for (prev, cur) in bigram_counts.keys():
            if prev == previous_token and cur != "<s>":
                candidates.add(cur)

    if "</s>" in getattr(model, "vocabulary", set()):
        candidates.add("</s>")

    if candidates:
        return sorted(candidates)

    fallback = []
    vocab = getattr(model, "vocabulary", set())
    if "<UNK>" in vocab:
        fallback.append("<UNK>")
    if "</s>" in vocab:
        fallback.append("</s>")

    if fallback:
        return fallback

    return sorted([w for w in vocab if w != "<s>"])


def bigram_generate_greedy(
    model,
    prompt_tokens: Sequence[str],
    max_new_tokens: int = 40,
    stop_token: str = "</s>",
) -> List[str]:
    if not getattr(model, "vocabulary", None):
        raise RuntimeError("BigramModel scheint nicht trainiert zu sein (vocabulary fehlt).")

    out = list(prompt_tokens)
    previous = out[-1] if out else "<s>"

    for _ in range(max_new_tokens):
        candidates = _bigram_candidates(model, previous)
        next_token = max(candidates, key=lambda w: model.conditional_probability(previous, w))
        out.append(next_token)
        if next_token == stop_token:
            break
        previous = next_token

    return out


def bigram_generate_sample(
    model,
    prompt_tokens: Sequence[str],
    max_new_tokens: int = 40,
    temperature: float = 1.0,
    stop_token: str = "</s>",
    seed: Optional[int] = None,
) -> List[str]:
    if not getattr(model, "vocabulary", None):
        raise RuntimeError("BigramModel scheint nicht trainiert zu sein (vocabulary fehlt).")

    rng = random.Random(seed)
    out = list(prompt_tokens)
    previous = out[-1] if out else "<s>"

    for _ in range(max_new_tokens):
        candidates = _bigram_candidates(model, previous)
        probs = [model.conditional_probability(previous, w) for w in candidates]
        probs = _apply_temperature(probs, temperature)

        next_token = rng.choices(candidates, weights=probs, k=1)[0]
        out.append(next_token)

        if next_token == stop_token:
            break
        previous = next_token

    return out


# ---------------------------------------------------------------------
# Transformer: Gerät, Laden, Fine-Tuning, Generierung
# ---------------------------------------------------------------------

def get_torch_device(prefer_cuda: bool = True) -> torch.device:
    """Wählt CUDA, Apple MPS, sonst CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_report(device: Optional[torch.device] = None) -> str:
    """Kurzer String fürs Logging."""
    device = device or get_torch_device()
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return f"cuda | {name} | {total_gb:.2f} GB"
    if device.type == "mps":
        return "mps | Apple Metal Performance Shaders"
    return "cpu"


@dataclass
class TransformerBundle:
    tokenizer: object
    model: object
    device: torch.device


def load_transformer(
    model_name: str = "sshleifer/tiny-gpt2",
    model_dir: Path | None = None,
    local_only: bool = False,
    prefer_cuda: bool = True,
) -> TransformerBundle:
    """Lädt Tokenizer/Modell und nutzt data/models als persistente Ablage."""
    from transformers import AutoModelForCausalLM, GPT2TokenizerFast

    device = get_torch_device(prefer_cuda=prefer_cuda)

    target_dir = Path(model_dir) if model_dir is not None else (MODELS_DIR / "tiny-gpt2")
    model_config = target_dir / "config.json"

    if model_config.exists():
        tokenizer = GPT2TokenizerFast.from_pretrained(str(target_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(str(target_dir), local_files_only=True)
    else:
        if local_only:
            raise FileNotFoundError(
                f"Lokales Modell nicht gefunden: {target_dir}. Bitte zuerst herunterladen."
            )
        tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(model_name)

        target_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(target_dir)
        model.save_pretrained(target_dir)

    model.to(device)

    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    return TransformerBundle(tokenizer=tokenizer, model=model, device=device)


def build_tokenized_dataset_texts(
    texts: Sequence[str],
    tokenizer,
    max_length: int = 128,
):
    """Erzeugt ein Hugging-Face Dataset und tokenisiert es (ohne Padding, Collator padded dynamisch)."""
    from datasets import Dataset

    dataset = Dataset.from_dict({"text": list(texts)})

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    return tokenized


def fine_tune_causal_lm(
    model,
    tokenizer,
    tokenized_dataset,
    output_dir: str,
    max_steps: int = 200,
    batch_size: int = 2,
    learning_rate: float = 2e-4,
    warmup_steps: int = 100,
    logging_steps: int = 50,
    gradient_accumulation_steps: int = 8,
    dataloader_num_workers: int = 2,
    eval_dataset=None,
    eval_steps: int = 500,
):
    """Mini-Fine-Tuning per Trainer mit Data Collator und kompatiblen TrainingArguments."""
    import inspect
    from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

    device = next(model.parameters()).device
    use_cuda = (device.type == "cuda")

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    do_eval = eval_dataset is not None

    sig = inspect.signature(TrainingArguments.__init__)
    params = sig.parameters

    training_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        num_train_epochs=1,
        max_steps=max_steps,
        logging_steps=logging_steps,
        save_steps=10_000,
        warmup_steps=warmup_steps,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation_steps,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_pin_memory=use_cuda,
        report_to=[],
    )

    # Mixed Precision nur setzen, wenn der Parameter existiert
    if "fp16" in params:
        training_kwargs["fp16"] = use_cuda

    # Evaluation: je nach Transformers-Version heißt der Parameter anders
    if do_eval:
        if "evaluation_strategy" in params:
            training_kwargs["evaluation_strategy"] = "steps"
        elif "eval_strategy" in params:
            training_kwargs["eval_strategy"] = "steps"
        else:
            # Keine Unterstützung in dieser Version -> Evaluation deaktivieren
            do_eval = False

    if do_eval and "eval_steps" in params:
        training_kwargs["eval_steps"] = eval_steps

    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        eval_dataset=eval_dataset if do_eval else None,
        data_collator=data_collator,
    )

    trainer.train()
    return trainer




def _encode_prompt(tokenizer, device: torch.device, prompt: str):
    return tokenizer(prompt, return_tensors="pt").to(device)


def generate_greedy_transformer(
    model,
    tokenizer,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = 60,
) -> str:
    inputs = _encode_prompt(tokenizer, device, prompt)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)


def generate_temperature_transformer(
    model,
    tokenizer,
    device: torch.device,
    prompt: str,
    temperature: float = 0.9,
    top_p: float = 0.92,
    top_k: Optional[int] = None,
    repetition_penalty: float = 1.1,
    no_repeat_ngram_size: int = 3,
    max_new_tokens: int = 120,
    min_new_tokens: int = 40,
) -> str:
    inputs = _encode_prompt(tokenizer, device, prompt)

    gen_kwargs = dict(
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    if top_k is not None:
        gen_kwargs["top_k"] = top_k

    with torch.inference_mode():
        output = model.generate(**inputs, **gen_kwargs)

    return tokenizer.decode(output[0], skip_special_tokens=True)


def generate_topk_transformer(
    model,
    tokenizer,
    device: torch.device,
    prompt: str,
    top_k: int = 40,
    max_new_tokens: int = 80,
) -> str:
    return generate_temperature_transformer(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=prompt,
        temperature=0.9,
        top_p=0.95,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
    )


def generate_topp_transformer(
    model,
    tokenizer,
    device: torch.device,
    prompt: str,
    top_p: float = 0.9,
    max_new_tokens: int = 80,
) -> str:
    return generate_temperature_transformer(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=prompt,
        temperature=0.8,
        top_p=top_p,
        top_k=None,
        max_new_tokens=max_new_tokens,
    )

def chunk_texts_by_tokens(
    texts: Sequence[str],
    tokenizer,
    chunk_length: int = 256,
    stride: int = 128,
    max_chunks: Optional[int] = None,
) -> List[str]:
    """
    Zerlegt Texte in überlappende Token-Chunks.
    Vorteil: Das Modell sieht Fortsetzungen über längere Abschnitte hinweg.

    chunk_length: Anzahl Tokens pro Chunk
    stride: Überlappung (kleiner = mehr Überlappung, mehr Daten)
    max_chunks: optionaler Deckel, um Laufzeit zu begrenzen
    """
    if chunk_length <= 8:
        raise ValueError("chunk_length ist zu klein.")
    if stride <= 0 or stride >= chunk_length:
        raise ValueError("stride muss > 0 und < chunk_length sein.")

    chunks: List[str] = []
    for text in texts:
        ids = tokenizer.encode(str(text), add_special_tokens=False)
        if not ids:
            continue

        start = 0
        while start < len(ids):
            end = start + chunk_length
            window = ids[start:end]
            if len(window) < 16:
                break

            chunk = tokenizer.decode(window, skip_special_tokens=True).strip()
            if chunk:
                chunks.append(chunk)

            if max_chunks is not None and len(chunks) >= max_chunks:
                return chunks

            start += stride

    return chunks

def compute_perplexity_causal_lm(
    model,
    tokenizer,
    texts: Sequence[str],
    max_length: int = 256,
    batch_size: int = 4,
) -> float:
    """
    Einfache Perplexity-Berechnung über durchschnittlichen Verlust (Loss).
    Nutzt teacher forcing: Labels = input_ids (Padding wird maskiert).
    """
    model.eval()
    device = next(model.parameters()).device

    if not texts:
        raise ValueError("texts ist leer.")

    losses: List[float] = []

    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i + batch_size]]

            enc = tokenizer(
                batch,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)

            input_ids = enc["input_ids"]
            attention_mask = enc.get("attention_mask", None)

            labels = input_ids.clone()
            pad_id = tokenizer.pad_token_id
            if pad_id is not None:
                labels[labels == pad_id] = -100

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = float(out.loss.detach().cpu())
            losses.append(loss)

    mean_loss = sum(losses) / max(1, len(losses))
    return float(math.exp(mean_loss))

def build_tokenized_dataset_texts(
    texts,
    tokenizer,
    max_length: int = 256,
):
    """Erzeugt ein Hugging-Face Dataset und tokenisiert es (ohne Padding, Collator padded dynamisch)."""
    from datasets import Dataset

    dataset = Dataset.from_dict({"text": list(texts)})

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    return tokenized

