import base64
import csv
import hashlib
import io
import time
from collections import Counter
from pathlib import Path

import openai
from PIL import Image, ImageDraw

MODEL = "gpt-image-2.6-sunburst"
SETTINGS = {"quality": "high", "complexity": "low"}
LOOK = {
    "small": "the dark periodontal ligament line around the root tip is widened, the thin white socket line (lamina dura) "
             "is lost at the tip, and a small faint hazy radiolucency surrounds it",
    "medium": "a round-to-oval area of reduced bone density centred on the root tip, with an ill-defined margin that fades "
              "gradually into the surrounding trabecular bone",
    "large": "an oval, slightly irregular radiolucency that encloses the root tip, with a fairly well-defined but soft margin "
             "and at most a thin, faint, incomplete white border on part of the outline",
}
BRACKET = {"small": 23, "medium": 33, "large": 48}
PROMPT = ("This is a real panoramic dental radiograph. Edit it so that tooth #{tooth} ({name}) shows chronic apical "
          "periodontitis: a {size} periapical lesion, about {mm} mm across (roughly {px} pixels), at its root tip. "
          "The four red corner brackets frame the root tip; keep the lesion inside them. Appearance: {look}. "
          "The lesion is continuous with the periodontal ligament space of this root, and the root tip sits just inside "
          "its edge, not on a stalk. It is only moderately darker than the neighbouring bone and clearly lighter than air "
          "or soft tissue, and the trabecular pattern and overlapping structures still show faintly through it. Its outline "
          "is slightly uneven, never a perfect circle, and has no bright ring. The second image is a crop of a real "
          "periapical lesion from another radiograph. Match its darkness, border and texture. Do not copy its tooth, "
          "anatomy or size. Do not change the tooth: keep the root's length, shape and position. If the brackets are not "
          "centred on the root tip, put the lesion at the real root tip. Keep everything else exactly as it is: same "
          "noise, blur, contrast and bone texture, no sharpening or cleaning. Remove the red brackets. Add no text or marks.")
TWO = ("This is a real panoramic dental radiograph. Edit it so that two teeth show chronic apical periodontitis, each "
       "with one periapical lesion at its root tip. Tooth #{t1} ({n1}): a {s1} lesion, about {mm1} mm across (roughly "
       "{px1} pixels). Appearance: {l1}. Tooth #{t2} ({n2}): a {s2} lesion, about {mm2} mm across (roughly {px2} "
       "pixels). Appearance: {l2}. Each set of four red corner brackets frames one of these root tips; keep each lesion "
       "inside its own brackets. Each lesion is continuous with the periodontal ligament space of its root, and the root "
       "tip sits just inside its edge, not on a stalk. Each is only moderately darker than the neighbouring bone and "
       "clearly lighter than air or soft tissue, and the trabecular pattern and overlapping structures still show faintly "
       "through it. Their outlines are slightly uneven, never a perfect circle, with no bright ring. The second image is "
       "a crop of a real periapical lesion from another radiograph. Match its darkness, border and texture. Do not copy "
       "its tooth, anatomy or size. Do not change the teeth: keep the roots' length, shape and position. If a set of "
       "brackets is not centred on a root tip, put that lesion at the real root tip. Keep everything else exactly as it "
       "is: same noise, blur, contrast and bone texture, no sharpening or cleaning. Remove all red brackets. Add no text "
       "or marks.")


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def brackets(lesions, size):
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for row in lesions:
        x, y, half = int(row["apex_x"]), int(row["apex_y"]), BRACKET[row["size"]]
        arm = max(11, round(0.36 * half))
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = x + sx * half, y + sy * half
                draw.line([(cx, cy), (cx - sx * arm, cy)], fill=(255, 40, 40, 205), width=3)
                draw.line([(cx, cy), (cx, cy - sy * arm)], fill=(255, 40, 40, 205), width=3)
    return layer


def text(lesions):
    if len(lesions) == 1:
        return PROMPT.format(**lesions[0], look=LOOK[lesions[0]["size"]])
    one, two = lesions
    return TWO.format(t1=one["tooth"], n1=one["name"], s1=one["size"], mm1=one["mm"], px1=one["px"], l1=LOOK[one["size"]],
                      t2=two["tooth"], n2=two["name"], s2=two["size"], mm2=two["mm"], px2=two["px"], l2=LOOK[two["size"]])


def edit(healthy, markup, prompt):
    width, height = (16 * round(side / 16) for side in healthy.size)
    result = openai.OpenAI().images.edit(
        model=MODEL, prompt=prompt, size=f"{width}x{height}", **SETTINGS,
        image=[("healthy.png", png(healthy.convert("RGB")), "image/png"), ("reference.png", REFERENCE, "image/png")],
        markup=("markup.png", png(markup), "image/png"))
    edited = Image.open(io.BytesIO(base64.b64decode(result.data[0].b64_json)))
    return edited, result._request_id, result.usage.input_tokens, result.usage.output_tokens


def waiting():
    sheet = Path("review/review.csv")
    decisions = {}
    for row in csv.DictReader(open(sheet)) if sheet.exists() else []:
        decisions.setdefault(row["attempt"], set()).add(row["decision"])
    failed = {attempt for attempt, d in decisions.items() if "reject" in d or d == {"none"}}
    return {row["image"] for row in csv.DictReader(open("data/gpt/log.csv"))
            if row["status"] == "ok" and row["attempt"] not in failed}


REFERENCE = Path("data/reference.png").read_bytes()
raw = Path("data/gpt/raw")
original = Path("data/gpt/original")
raw.mkdir(parents=True, exist_ok=True)
original.mkdir(exist_ok=True)
log = Path("data/gpt/log.csv")
new_log = not log.exists()
attempts = Counter() if new_log else Counter(row["image"] for row in csv.DictReader(open(log)))
done = set() if new_log else waiting()

with open(log, "a", newline="") as f:
    writer = csv.writer(f)
    if new_log:
        writer.writerow(["image", "attempt", "time", "status", "model", "library", "settings", "prompt", "healthy_sha256", "markup_sha256",
                         "reference_sha256", "output_sha256", "request_id", "input_tokens", "output_tokens"])
    images = {}
    for row in csv.DictReader(open("prompts.csv")):
        images.setdefault(row["image"], []).append(row)
    for image, lesions in [item for item in images.items() if item[0] not in done]:
        attempt = attempts[image]
        attempts[image] += 1
        healthy = Image.open(Path("data/dentex_plain/images") / image)
        markup = brackets(lesions, healthy.size)
        prompt = text(lesions)
        out = raw / f"{Path(image).stem}_s{attempt}.png"
        common = [image, out.name, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())]
        setup = [MODEL, f"openai {openai.__version__}", SETTINGS, prompt]
        hashes = [sha(png(healthy.convert("RGB"))), sha(png(markup)), sha(REFERENCE)]
        try:
            edited, request, tokens_in, tokens_out = edit(healthy, markup, prompt)
        except openai.BadRequestError as error:
            if "safety system" not in str(error):
                raise
            writer.writerow(common + ["refused"] + setup + hashes + ["", error.request_id, "", ""])
            f.flush()
            print(out.name, "refused")
            continue
        edited.save(original / out.name)
        edited.convert("L").resize(healthy.size, Image.LANCZOS).save(out)
        writer.writerow(common + ["ok"] + setup + hashes
                        + [sha(out.read_bytes()), request, tokens_in, tokens_out])
        f.flush()
        print(out)
