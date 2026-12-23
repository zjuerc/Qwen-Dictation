"""Local inference subprocess for one model and one request."""
import argparse
import gc
from importlib.machinery import PathFinder
from importlib.metadata import PathDistribution
import json
import os
from pathlib import Path
import re
import subprocess
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

MODELS = Path(__file__).resolve().parent / "models"
WEEKDAY_ZH = r"(?:本|这|下|上)?(?:周|星期)[一二三四五六日天]"
WEEKDAY_EN = r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
CLEANUP_PROMPT = Path(__file__).resolve().with_name("cleanup_prompt.json")


def report(**message):
    print("QWEN_EVENT " + json.dumps(message, ensure_ascii=True), flush=True)


class CudaTorchFinder:
    """Use the existing CUDA build without importing Miniconda's other packages."""

    def __init__(self, directory):
        self.directory = directory

    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("torch", "functorch", "torchgen"):
            return PathFinder.find_spec(fullname, [str(self.directory)])
        return None

    def find_distributions(self, context):
        if context.name == "torch":
            return (PathDistribution(path) for path in self.directory.glob("torch-*.dist-info"))
        return ()


def load_asr(device, dtype):
    from qwen_asr import Qwen3ASRModel

    report(status=f"Loading speech model ({device})…")
    return Qwen3ASRModel.from_pretrained(
        str(MODELS / "Qwen3-ASR-0.6B"), dtype=dtype, device_map=device,
        max_inference_batch_size=1, max_new_tokens=1024, local_files_only=True,
    )


def transcribe(source, device, dtype, terms=(), loaded=None):
    import numpy as np
    import soundfile as sf

    model = loaded if loaded is not None else load_asr(device, dtype)
    results = []
    context = ""
    if terms:
        context = "Relevant spellings for names and terms. Use them only when they match the speech.\n" + "\n".join(terms)
    with sf.SoundFile(source) as audio:
        rate = audio.samplerate
        while audio.tell() < audio.frames:
            start = audio.tell()
            samples = audio.read(rate * 36, dtype="float32", always_2d=True).mean(axis=1)
            width = round(rate * 0.08)
            cut = None
            if len(samples) >= rate * 5:
                windows = samples[: len(samples) // width * width].reshape(-1, width)
                quiet = np.mean(windows ** 2, axis=1) < 0.006 ** 2
                edges = np.diff(np.pad(quiet.astype(np.int8), (1, 1)))
                for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                    middle = (int(left) + int(right)) * width // 2
                    if (right - left) * width >= rate * 0.72 and rate * 3 <= middle <= len(samples) - rate:
                        cut = middle
                        break
            if cut is None and len(samples) == rate * 36 and start + len(samples) < audio.frames:
                # Bound long continuous speech by cutting at the quietest point near the end.
                tail = samples[rate * 30:]
                windows = tail[: len(tail) // width * width].reshape(-1, width)
                cut = rate * 30 + int(np.argmin(np.mean(windows ** 2, axis=1))) * width + width // 2
            if cut is not None:
                samples = samples[:cut]
                audio.seek(start + cut)
            if np.max(np.abs(samples)) > 0.0001:
                result = model.transcribe(audio=(samples, rate), context=context, language=None)
                results.append(result[0].text.strip())
            report(status="Transcribing audio…", progress=round(100 * audio.tell() / audio.frames))
    return "\n".join(filter(None, results))


def passages(text, tokenizer, limit=360):
    """Keep ordinary sentence boundaries and split very long runs by token count."""
    group = ""
    for sentence in re.split(r"(?<=[。！？])\s*|(?<=[.!?])\s+|\n+", text):
        if not sentence.strip():
            continue
        tokens = tokenizer.encode(sentence, add_special_tokens=False)
        if len(tokens) > limit:
            if group:
                yield group
                group = ""
            for offset in range(0, len(tokens), limit):
                yield tokenizer.decode(tokens[offset:offset + limit])
            continue
        combined = f"{group} {sentence}".strip()
        if group and len(tokenizer.encode(combined, add_special_tokens=False)) > limit:
            yield group
            combined = sentence
        group = combined
    if group:
        yield group


def remove_clear_disfluencies(text):
    """Remove explicit hesitation sounds and same-type weekday corrections."""
    text = re.sub(
        rf"{WEEKDAY_ZH}[，,\s]+(?:[啊呃嗯]+)?(?:不对|说错了)[，,\s]+(?={WEEKDAY_ZH})",
        "",
        text,
    )
    text = re.sub(
        rf"\b(?:{WEEKDAY_EN}),\s*(?:sorry|I mean),\s*(?=(?:{WEEKDAY_EN})\b)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"(^|[，。！？、\s])[嗯呃唔]+(?:[，、…]+|\s+)(?=\S)", r"\1", text)
    text = re.sub(
        r"(?:,\s*)?\b(?:u+m+|u+h+|e+r+m+|h+m{2,}|a+h+|u+r{2,})\b"
        r"(?:[ \t]*[,，…]+|[ \t]*\.{2,})?[ \t]*",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"[ \t]{2,}", " ", text.strip())
    return re.sub(r"[ \t]+(?=[,.;!?，。！？])", "", text)


def preserves_languages(source, edited):
    """Reject output that replaces most Mandarin or English text with another language."""
    for script in (r"[\u3400-\u9fff]", r"[A-Za-z]"):
        before = len(re.findall(script, source))
        after = len(re.findall(script, edited))
        if before and after < max(1, before // 2):
            return False
    return True


def read_cleanup_prompts():
    try:
        settings = json.loads(CLEANUP_PROMPT.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not load {CLEANUP_PROMPT.name}. {error}") from error
    if not isinstance(settings, dict):
        raise ValueError(f"{CLEANUP_PROMPT.name} must contain a JSON object.")

    prompts = {}
    for field in ("default", "mandarin_intro", "mandarin_punctuation", "glossary_instructions", "model_check"):
        lines = settings.get(field)
        if not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
            raise ValueError(f"{CLEANUP_PROMPT.name}: {field!r} must be an array of text lines.")
        prompt = "\n".join(lines)
        if not prompt.strip():
            raise ValueError(f"{CLEANUP_PROMPT.name}: {field!r} must contain prompt text.")
        prompts[field] = prompt
    return prompts


def load_cleanup(device, dtype):
    prompts = read_cleanup_prompts()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    report(status=f"Loading cleanup model ({device})…")
    path = str(MODELS / "Qwen3.5-0.8B")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=dtype,
    ).to(device).eval()
    return model, tokenizer, prompts


def clean(source, device, dtype, terms=(), loaded=None):
    model, tokenizer, prompts = loaded if loaded is not None else load_cleanup(device, dtype)
    original = source.read_text(encoding="utf-8")
    prepared = remove_clear_disfluencies(original)
    chunks = list(passages(prepared or original, tokenizer))
    results = []
    for index, chunk in enumerate(chunks, 1):
        relevant = {key: values for key, values in terms.items() if key in chunk} if terms else {}
        prompt = prompts["default"]
        if re.search(r"[\u3400-\u9fff]", chunk):
            prompt = "\n\n".join((prompts["mandarin_intro"], prompt, prompts["mandarin_punctuation"]))
        if relevant:
            prompt += "\n" + prompts["glossary_instructions"] + "\n" + json.dumps(relevant, ensure_ascii=False)
        ids = tokenizer.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": chunk}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt", return_dict=True,
        ).to(device)
        budget = max(128, ids.input_ids.shape[1] + 80)
        output = model.generate(**ids, max_new_tokens=budget, do_sample=False)
        generated = output[0, ids.input_ids.shape[1]:]
        edited = tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not edited or len(generated) >= budget or "<think>" in edited or not preserves_languages(chunk, edited):
            edited = chunk
        edited = remove_clear_disfluencies(edited) or chunk
        results.append(edited)
        report(status="Cleaning transcript…", progress=round(100 * index / len(chunks)))
    return "\n".join(results)


def retry_on_cpu(args, reason):
    report(status="Continuing on CPU…", progress=0, fallback=reason, retry_cpu=args.gui)
    if args.gui:
        raise SystemExit(0)
    command = [sys.executable, "-u", __file__, args.task, str(args.source), "--cpu"]
    if args.glossary:
        command.extend(["--glossary", str(args.glossary)])
    raise SystemExit(subprocess.call(command))


def torch_supports_cuda(package):
    version_file = package / "version.py"
    if not version_file.is_file():
        return False
    return bool(re.search(
        r"^cuda(?:\s*:[^=\r\n]+)?\s*=\s*['\"]\d+",
        version_file.read_text(encoding="utf-8"),
        re.MULTILINE,
    ))


def use_base_cuda_torch():
    """Reuse CUDA PyTorch from the interpreter that created the worker environment."""
    if sys.prefix == sys.base_prefix:
        return False
    installed = PathFinder.find_spec("torch")
    if installed and installed.origin and torch_supports_cuda(Path(installed.origin).parent):
        return False
    base_packages = Path(sys.base_prefix) / "Lib" / "site-packages"
    if not torch_supports_cuda(base_packages / "torch"):
        return False
    sys.meta_path.insert(0, CudaTorchFinder(base_packages))
    return True


def check_loaded_model(task, loaded, device):
    """Run a short local inference without microphone input."""
    if task == "asr":
        import numpy as np

        token_limit = loaded.max_new_tokens
        try:
            loaded.max_new_tokens = 2
            loaded.transcribe(audio=(np.zeros(8000, dtype=np.float32), 16000), language="Chinese")
        finally:
            loaded.max_new_tokens = token_limit
    else:
        model, tokenizer, prompts = loaded
        inputs = tokenizer.apply_chat_template(
            [{"role": "system", "content": prompts["model_check"]},
             {"role": "user", "content": "模型检查。"}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt", return_dict=True,
        ).to(device)
        model.generate(**inputs, max_new_tokens=2, do_sample=False)


def serve(task, *, force_cpu):
    """Keep one model in RAM and accept a line of JSON for each request."""
    try:
        configured_cuda = not force_cpu and use_base_cuda_torch()
        import torch

        use_gpu = not force_cpu and torch.cuda.is_available()
    except (ImportError, OSError, RuntimeError) as error:
        if force_cpu:
            raise
        report(fallback=f"The NVIDIA CUDA runtime could not load. {error}", retry_cpu=True)
        return
    if configured_cuda and not use_gpu:
        report(fallback="PyTorch could not start an NVIDIA CUDA device.", retry_cpu=True)
        return
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    dtype = torch.float16 if use_gpu else torch.float32
    loader, operation = (load_asr, transcribe) if task == "asr" else (load_cleanup, clean)
    loaded = loader("cpu", dtype)
    if task == "asr":
        # The ASR wrapper caches its model device separately from the weights.
        weights = loaded.model
    else:
        weights = loaded[0]
    device = "cuda:0" if use_gpu else "cpu"
    if not use_gpu and not force_cpu:
        report(fallback="The NVIDIA CUDA runtime is unavailable.")
    report(loaded=True, device=device)
    resident = False

    def place_weights(target):
        weights.to(target)
        if task == "asr":
            loaded.device = torch.device(target)

    for line in sys.stdin:
        if not line.strip():
            continue
        checking = False
        keep_on_gpu = False
        try:
            request = json.loads(line)
            if request.get("offload"):
                if resident:
                    place_weights("cpu")
                    torch.cuda.empty_cache()
                    resident = False
                report(offloaded=True, resident=False)
                continue
            checking = request.get("check") is True
            keep_on_gpu = use_gpu and request.get("resident") is True
            if use_gpu:
                torch.cuda.reset_peak_memory_stats()
                if not resident:
                    report(status="Moving the model to the GPU…")
                    place_weights(device)
                    resident = True
            if checking:
                check_loaded_model(task, loaded, device)
            else:
                result = operation(Path(request["source"]), device, dtype, request.get("terms", ()), loaded)
            if use_gpu:
                peak_vram = torch.cuda.max_memory_reserved()
                if not keep_on_gpu:
                    place_weights("cpu")
                    resident = False
                torch.cuda.empty_cache()
            if checking:
                report(ready=True, device=device, resident=resident)
            elif use_gpu:
                report(result=result, device=device, peak_vram_bytes=peak_vram, resident=resident)
            else:
                report(result=result, device=device)
            continue
        except Exception as error:
            message = str(error).lower()
            if keep_on_gpu and (
                isinstance(error, torch.cuda.OutOfMemoryError)
                or "out of memory" in message
                or "status_alloc_failed" in message
            ):
                memory_error = str(error)
            elif use_gpu:
                # Exit so the CPU retry starts only after this CUDA context is gone.
                report(fallback=f"NVIDIA GPU processing failed. {error}", retry_cpu=True)
                return
            elif checking:
                report(error=str(error))
                return
            else:
                report(error=str(error), request_finished=True)
                continue
        # Free tensors after the exception traceback is released, including a partial GPU transfer.
        try:
            gc.collect()
            place_weights("cpu")
            resident = False
            torch.cuda.empty_cache()
        except Exception as error:
            report(fallback=f"NVIDIA GPU recovery failed. {error}", retry_cpu=True)
            return
        report(resident_oom=memory_error, resident=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("asr", "clean"))
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--glossary", type=Path, help="Local JSON vocabulary list or correction map.")
    parser.add_argument("--gui", action="store_true", help=argparse.SUPPRESS)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true")
    device.add_argument("--gpu", action="store_true", help="Require CUDA and fail without CPU fallback.")
    args = parser.parse_args()
    if args.serve:
        serve(args.task, force_cpu=args.cpu)
        return
    if args.source is None:
        parser.error("source is required unless --serve is used")
    terms = json.loads(args.glossary.read_text(encoding="utf-8")) if args.glossary else ()
    use_installed_cuda = False
    try:
        use_installed_cuda = not args.cpu and use_base_cuda_torch()
        if use_installed_cuda:
            report(gpu_attempt=True)
        import torch
    except (ImportError, OSError, RuntimeError) as error:
        if not use_installed_cuda or args.gpu:
            raise
        retry_on_cpu(args, f"The NVIDIA CUDA runtime could not load. {error}")
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    operation = transcribe if args.task == "asr" else clean
    cuda_error = None
    try:
        cuda_available = not args.cpu and torch.cuda.is_available()
    except (OSError, RuntimeError) as error:
        if args.gpu:
            raise
        cuda_error = str(error)
        cuda_available = False
    if args.gpu and not cuda_available:
        raise RuntimeError("CUDA GPU is unavailable to PyTorch.")
    if cuda_available:
        if not use_installed_cuda:
            report(gpu_attempt=True)
        try:
            result = operation(args.source, "cuda:0", torch.float16, terms)
            report(result=result, device="cuda:0", peak_vram_bytes=torch.cuda.max_memory_reserved())
            return
        except (OSError, RuntimeError) as error:
            if args.gpu:
                raise
            cuda_error = str(error)
            print(f"GPU inference failed: {error}", file=sys.stderr, flush=True)
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass
        retry_on_cpu(args, f"NVIDIA GPU processing failed. {cuda_error}")
    elif not args.cpu:
        reason = "PyTorch could not start an NVIDIA CUDA device."
        if not use_installed_cuda and torch.version.cuda is None:
            reason = "The NVIDIA CUDA runtime is not installed."
        if cuda_error:
            reason += " " + cuda_error
        if use_installed_cuda:
            retry_on_cpu(args, reason)
        report(status="Continuing on CPU…", progress=0, fallback=reason)
    report(result=operation(args.source, "cpu", torch.float32, terms), device="cpu")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        report(error=str(error))
        raise
