import os
import fitz  # PyMuPDF
from PIL import Image
from PIL import ImageOps, ImageFilter
import tempfile
import torch
from transformers import AutoModel, AutoTokenizer
import re
import json
import csv
from typing import Any, Optional, Literal
from contextlib import contextmanager
from pathlib import Path


MODEL_NAME = "deepseek-ai/DeepSeek-OCR"  # or "deepseek-ai/DeepSeek-OCR-2"

_REF_DET_RE = re.compile(r"<\|ref\|>.*?<\|/ref\|>|<\|det\|>.*?<\|/det\|>", re.DOTALL)

PROMPT_JSON_PRIMARY = (
    "<image>\n"
    "Extract the materials list line-items from this document.\n"
    "Output ONLY a valid JSON array. No markdown, no bullets, no commentary.\n"
    "Schema for each item:\n"
    '{ "quantity": "...", "description": "...", "original_text": "...", "confidence": "high|medium|low" }\n'
    "If a line is missing material specs, carry forward the most recent specs from above.\n"
    "Return [] if no items.\n"
)

PROMPT_JSON_RETRY = (
    "<image>\n"
    "Return ONLY a VALID JSON array of objects with keys: quantity, description, original_text, confidence.\n"
    "Do not output markdown. Do not output bullet points.\n"
    "Your first character must be '[' and your last character must be ']'.\n"
    "Return [] if unsure.\n"
)

PROMPT_TEXT_OCR = (
    "<image>\n"
    "Free OCR."
)

PROMPT_MARKDOWN = (
    "<image>\n"
    "Convert the document to markdown. Preserve tables and line breaks. "
)

def _read_text_file(path: Optional[str]) -> str:
    if not path:
        return ""
    return Path(path).read_text(encoding="utf-8").strip()

def _build_prompt(base_prompt: str, hints: str = "") -> str:
    """
    Keep hints SHORT. Long prompts tend to reduce OCR quality (model starts "following instructions"
    instead of reading the page).
    """
    hints = (hints or "").strip()
    if not hints:
        return base_prompt
    return (
        base_prompt.strip()
        + "\n\n"
        + "Hints (use these spellings if ambiguous; do not invent items):\n"
        + hints
        + "\n"
    )

def _parse_replacements(items: list[str]) -> dict[str, str]:
    """
    Parse repeated --replace arguments of form 'from=to'
    """
    out: dict[str, str] = {}
    for it in items:
        if "=" not in it:
            continue
        k, v = it.split("=", 1)
        k, v = k.strip(), v.strip()
        if k:
            out[k] = v
    return out

def _apply_replacements(text: str, replacements: dict[str, str]) -> str:
    """
    Conservative, word-boundary, case-insensitive replacements.
    Example: slabs -> studs
    """
    for src, dst in replacements.items():
        if not src:
            continue
        text = re.sub(rf"\\b{re.escape(src)}\\b", dst, text, flags=re.IGNORECASE)
    return text

@contextmanager
def _force_bf16_to_fp16():
    """
    DeepSeek-OCR's remote `infer()` hardcodes bf16 (tensor.to(bfloat16) + autocast(bfloat16)).
    V100 does NOT support bf16, so we transparently remap bf16 -> fp16 during the call.
    """
    orig_tensor_to = torch.Tensor.to
    orig_autocast = torch.autocast

    def _tensor_to(self, *args, **kwargs):
        if args and args[0] is torch.bfloat16:
            args = (torch.float16,) + args[1:]
        if kwargs.get("dtype") is torch.bfloat16:
            kwargs["dtype"] = torch.float16
        return orig_tensor_to(self, *args, **kwargs)

    def _autocast(device_type, dtype=None, **kwargs):
        if dtype is torch.bfloat16:
            dtype = torch.float16
        return orig_autocast(device_type, dtype=dtype, **kwargs)

    torch.Tensor.to = _tensor_to  # type: ignore[assignment]
    torch.autocast = _autocast  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.Tensor.to = orig_tensor_to  # type: ignore[assignment]
        torch.autocast = orig_autocast  # type: ignore[assignment]

def _cleanup_ocr_text(s: str) -> str:
    # Some prompts/settings can yield grounding markup; strip it if present.
    s = _REF_DET_RE.sub("", s)
    return s.strip()

def _extract_first_json_array(text: str) -> Optional[list[Any]]:
    """
    Best-effort extraction of a JSON array from model output.
    Handles cases where the model adds pre/postamble text.
    """
    text = text.strip()
    start = text.find("[")
    if start == -1:
        return None
    decoder = json.JSONDecoder()
    try:
        obj, _end = decoder.raw_decode(text[start:])
        return obj if isinstance(obj, list) else None
    except json.JSONDecodeError:
        # Fallback: try last closing bracket window
        end = text.rfind("]")
        if end == -1 or end <= start:
            return None
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, list) else None
        except json.JSONDecodeError:
            return None

def _write_csv(rows: list[dict[str, Any]], out_path: str) -> None:
    fieldnames = ["quantity", "description", "original_text", "confidence"]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else str(r.get(k))) for k in fieldnames})


def _parse_items_from_text_fallback(text: str) -> list[dict[str, str]]:
    """
    Heuristic fallback when the model won't emit strict JSON:
    - Parse markdown-like tables: | qty | desc... |
    - Parse simple lines: "<qty> <rest of line>"
    """
    items: list[dict[str, str]] = []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    def add_item(qty: str, desc: str, orig: str, conf: str = "medium") -> None:
        if not qty and not desc:
            return
        items.append(
            {
                "quantity": qty.strip(),
                "description": desc.strip(),
                "original_text": orig.strip(),
                "confidence": conf,
            }
        )

    # 1) markdown table rows
    for ln in lines:
        if ln.count("|") >= 3 and ln.startswith("|") and ln.endswith("|"):
            cols = [c.strip() for c in ln.strip("|").split("|")]
            if all(set(c) <= {"-", ":"} for c in cols if c):  # separator row
                continue
            if cols and cols[0] and re.fullmatch(r"[0-9]+", cols[0]):
                qty = cols[0]
                desc = " ".join(c for c in cols[1:] if c)
                add_item(qty, desc, ln, "medium")

    # 2) simple "<qty> rest" lines
    for ln in lines:
        m = re.match(r"^([0-9]{1,4})\\s+(.+)$", ln)
        if m:
            add_item(m.group(1), m.group(2), ln, "low")

    return items

def load_model(
    model_name: str = MODEL_NAME,
    device: str = "cuda",
    *,
    dtype: Literal["bf16", "fp16"] = "bf16",
    attn_impl: Literal["eager", "flash_attention_2"] = "eager",
    max_new_tokens_cap: int = 2048,
):
    """
    Notes:
    - Some GPUs/drivers are flaky with bf16 or eager attention. If you hit CUDA asserts/cublas failures,
      re-run with dtype=fp16 and/or attn_impl=flash_attention_2 (if installed).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if dtype == "bf16" and not torch.cuda.is_bf16_supported():
        # V100 and older GPUs: bf16 is not supported.
        dtype = "fp16"
    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_safetensors=True,
        _attn_implementation=attn_impl,
        torch_dtype=torch_dtype,
    )
    model.eval()
    if device != "cuda":
        raise ValueError(
            "DeepSeek-OCR's `infer()` implementation in this checkpoint calls `.cuda()` internally. "
            "Please run with --device cuda."
        )
    model = model.cuda()

    # The upstream `infer()` hard-codes max_new_tokens=8192 which can exceed the model's max length
    # once image tokens are added, and may stall/behave poorly. Cap it to something reasonable.
    _orig_generate = model.generate

    def _generate_with_cap(*args, **kwargs):
        # The upstream `infer()` sets max_new_tokens=8192. Cap it to avoid exceeding context,
        # but keep it large enough not to truncate tables.
        kwargs["max_new_tokens"] = min(int(kwargs.get("max_new_tokens", max_new_tokens_cap)), max_new_tokens_cap)
        return _orig_generate(*args, **kwargs)

    model.generate = _generate_with_cap
    return tokenizer, model


def pdf_to_images(pdf_path: str, dpi: int = 200):
    doc = fitz.open(pdf_path)
    images = []
    for page_index in range(len(doc)):
        page = doc[page_index]
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("RGB")
        images.append(img)
    doc.close()
    return images


prompt = PROMPT_JSON_PRIMARY

def run_deepseek_ocr_on_image(
    image: Image.Image,
    tokenizer,
    model,
    *,
    tmp_dir: str,
    page_index: int,
    prompt_text: str = PROMPT_JSON_PRIMARY,
    base_size: int = 1024,
    image_size: int = 640,
    crop_mode: bool = True,
    dtype: Literal["bf16", "fp16"] = "bf16",
    post_replacements: Optional[dict[str, str]] = None,
):
    """
    Use the model's official `infer()` helper, which handles all required
    image preprocessing and constructs the expected `images=[(images_crop, images_ori)]`
    structure internally.
    """

    image_path = os.path.join(tmp_dir, f"page_{page_index:04d}.png")
    image.save(image_path)

    # infer(..., eval_mode=True) returns the decoded text (no streaming to stdout).
    # Prompt note: using `<|grounding|>` often produces `<|ref|>`/`<|det|>` tags instead of plain OCR.
    #prompt = "<image>\nFree OCR. "
    # If bf16 isn't supported (e.g. V100), remap DeepSeek's internal bf16 to fp16.
    use_fp16_shim = (dtype == "fp16") or (not torch.cuda.is_bf16_supported())
    if use_fp16_shim:
        with _force_bf16_to_fp16():
            out = model.infer(
                tokenizer,
                prompt=prompt_text,
                image_file=image_path,
                output_path=tmp_dir,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                save_results=False,
                test_compress=False,
                eval_mode=True,
            )
    else:
        out = model.infer(
            tokenizer,
            prompt=prompt_text,
            image_file=image_path,
            output_path=tmp_dir,
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
            save_results=False,
            test_compress=False,
            eval_mode=True,
        )
    out = _cleanup_ocr_text(out)
    if post_replacements:
        out = _apply_replacements(out, post_replacements)
    return out


def ocr_pdf(
    pdf_path: str,
    *,
    device: str = "cuda",
    model_name: str = MODEL_NAME,
    dpi: int = 200,
    base_size: int = 1024,
    image_size: int = 640,
    crop_mode: bool = True,
    prompt_text: str = PROMPT_TEXT_OCR,
    preprocess: bool = False,
    dtype: Literal["bf16", "fp16"] = "bf16",
    attn_impl: Literal["eager", "flash_attention_2"] = "eager",
    max_pages: Optional[int] = None,
    max_new_tokens: int = 2048,
    post_replacements: Optional[dict[str, str]] = None,
):
    tokenizer, model = load_model(
        model_name=model_name,
        device=device,
        dtype=dtype,
        attn_impl=attn_impl,
        max_new_tokens_cap=max_new_tokens,
    )
    pages = pdf_to_images(pdf_path, dpi=dpi)

    page_texts = []
    tmp_dir = tempfile.mkdtemp(prefix="deepseek_ocr_")
    for i, img in enumerate(pages, start=1):
        if max_pages is not None and i > max_pages:
            break
        print(f"Processing page {i}/{len(pages)}...")
        if preprocess:
            img = ImageOps.autocontrast(img.convert("L")).convert("RGB").filter(ImageFilter.SHARPEN)
        text = run_deepseek_ocr_on_image(
            img,
            tokenizer,
            model,
            tmp_dir=tmp_dir,
            page_index=i,
            prompt_text=prompt_text,
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
            dtype=dtype,
            post_replacements=post_replacements,
        )
        page_texts.append(f"## Page {i}\n\n{text}")

    return "\n\n".join(page_texts)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run DeepSeek-OCR on a PDF using PyTorch.")
    parser.add_argument("pdf_path", type=str, help="Path to input PDF file")
    parser.add_argument("--attn", choices=["eager", "flash_attention_2"], default="eager", 
                        help="Attention impl (flash_attention_2 if installed is often more stable/faster)",)
    parser.add_argument("--base-size", type=int, default=1024, help="Global view size")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--dpi", type=int, default=300, help="PDF render DPI (try 300-400 for handwriting)")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="fp16", help="Compute dtype (fp16 is safer on some GPUs)")
    parser.add_argument("--hints-file", type=str, default=None,
                        help="Optional text file with short glossary/hints appended to the prompt",)
    parser.add_argument("--image-size", type=int, default=768, help="Local/crop view size (OCR-2 recommends 768)")
    parser.add_argument("--max-pages", type=int, default=None, help="Only process first N pages (debug/speed)")
    parser.add_argument("--max-new-tokens", type=int, default=8192, help="Generation cap (avoid truncation)")
    parser.add_argument("--mode", choices=["raw", "markdown", "json", "csv"], default="raw", 
                        help="raw: best-effort OCR text; markdown: layout-ish; json/csv: structured extraction",)
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="HF model id (e.g. deepseek-ai/DeepSeek-OCR-2)")
    parser.add_argument("--no-crop", action="store_true", help="Disable crop mode")
    parser.add_argument("--out", type=str, default="out.txt", help="Optional output .md or .txt file")
    parser.add_argument("--preprocess", action="store_true", help="Apply autocontrast+sharpen to pages")
    parser.add_argument( "--replace", action="append", default=[],
                        help="Post-OCR word replacement, form 'from=to' (repeatable). Example: --replace slabs=studs",)
    args = parser.parse_args()

    crop_mode = not args.no_crop

    # Model-specific default sizing: OCR-2 recommends image_size=768; OCR-1 generally expects 640.
    if args.image_size == 768 and "OCR-2" not in args.model and "OCR2" not in args.model:
        # If user didn't intend OCR-2, be conservative.
        args.image_size = 640

    # If CSV is requested, run page-by-page so we can parse/repair JSON per page
    # while keeping the model instance in scope for repair.
    if args.mode == "csv" or args.out.lower().endswith(".csv"):
        tokenizer, model = load_model(
            model_name=args.model,
            device=args.device,
            dtype=args.dtype,
            attn_impl=args.attn,
            max_new_tokens_cap=args.max_new_tokens,
        )
        pages = pdf_to_images(args.pdf_path, dpi=args.dpi)
        tmp_dir = tempfile.mkdtemp(prefix="deepseek_ocr_")

        all_rows: list[dict[str, Any]] = []
        for i, img in enumerate(pages, start=1):
            if args.max_pages is not None and i > args.max_pages:
                break
            print(f"Processing page {i}/{len(pages)}...")
            if args.preprocess:
                img = ImageOps.autocontrast(img.convert("L")).convert("RGB").filter(ImageFilter.SHARPEN)
            page_text = run_deepseek_ocr_on_image(
                img,
                tokenizer,
                model,
                tmp_dir=tmp_dir,
                page_index=i,
                prompt_text=PROMPT_JSON_PRIMARY,
                base_size=args.base_size,
                image_size=args.image_size,
                crop_mode=crop_mode,
                dtype=args.dtype,
            )

            arr = _extract_first_json_array(page_text)
            if arr is None:
                page_text_2 = run_deepseek_ocr_on_image(
                    img,
                    tokenizer,
                    model,
                    tmp_dir=tmp_dir,
                    page_index=i,
                    prompt_text=PROMPT_JSON_RETRY,
                    base_size=args.base_size,
                    image_size=args.image_size,
                    crop_mode=crop_mode,
                    dtype=args.dtype,
                )
                arr = _extract_first_json_array(page_text_2) or []

            added = False
            for item in arr:
                if isinstance(item, dict):
                    all_rows.append(item)
                    added = True

            if not added:
                raw_text = run_deepseek_ocr_on_image(
                    img,
                    tokenizer,
                    model,
                    tmp_dir=tmp_dir,
                    page_index=i,
                    prompt_text=PROMPT_TEXT_OCR,
                    base_size=args.base_size,
                    image_size=args.image_size,
                    crop_mode=crop_mode,
                    dtype=args.dtype,
                )
                for item in _parse_items_from_text_fallback(raw_text):
                    all_rows.append(item)

        _write_csv(all_rows, args.out)
        print(f"CSV output written to {args.out}")
        raise SystemExit(0)

    if args.mode == "markdown":
        prompt_text = PROMPT_MARKDOWN
    elif args.mode == "raw":
        prompt_text = PROMPT_TEXT_OCR
    else:
        prompt_text = PROMPT_JSON_PRIMARY

    hints = _read_text_file(args.hints_file)
    prompt_text = _build_prompt(prompt_text, hints=hints)
    post_replacements = _parse_replacements(args.replace)

    result = ocr_pdf(
        args.pdf_path,
        device=args.device,
        model_name=args.model,
        dpi=args.dpi,
        base_size=args.base_size,
        image_size=args.image_size,
        crop_mode=crop_mode,
        prompt_text=prompt_text,
        preprocess=args.preprocess,
        dtype=args.dtype,
        attn_impl=args.attn,
        max_pages=args.max_pages,
        max_new_tokens=args.max_new_tokens,
        post_replacements=post_replacements,
    )

    # If user asked for CSV, parse JSON per page and write deterministic CSV.
    # (CSV handled above)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"OCR output written to {args.out}")
    else:
        print(result)
