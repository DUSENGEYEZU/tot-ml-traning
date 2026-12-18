"""Lab 9: a web page in front of the tomato-leaf network of Day 5, served from your own computer.

    conda activate mltot
    cd C:\\ML-ToT\\leaf_page
    python leaf_page.py              only this computer can open the page (and a tunnel: see README.md)
    python leaf_page.py --lan        also the computers and telephones on the same network

The page is then at http://127.0.0.1:8010 . Stop the program with Ctrl + C.

The program needs nothing beyond the course installation. A photograph that arrives is classified and
forgotten: nothing is written to the disk.
"""
import argparse
import base64
import io
import os
import socket
import threading
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")          # keep TensorFlow's start-up messages quiet

import keras
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from keras import layers
from PIL import Image, ImageOps

CLASSES = ['early_blight', 'healthy', 'late_blight', 'leaf_mold']      # in the order of the labs
SIZE = 64                                   # the network was trained on images of 64 x 64 pixels
THRESHOLD = 0.7                             # below this confidence the page gives no answer (Lab 6b, Step 6.3)
MAX_BYTES = 12 * 1024 * 1024                # a larger upload is refused
MODEL_FILE = Path(os.environ.get("LEAF_MODEL", Path(__file__).resolve().parent.parent / "my_results" / "lab5_my_cnn.keras"))
EXPECTED = {"lab5_my_cnn.keras": [0.0902, 0.772, 0.1346, 0.0032]}    # output for the fixed input, on the training computer


# ── the network ───────────────────────────────────────────────────────────────────────────────────────
def build_cnn():
    """The network of Labs 5 and 6b, without trained weights."""
    network = keras.Sequential([keras.Input(shape=(SIZE, SIZE, 3)), layers.RandomFlip("horizontal_and_vertical"),
                                layers.RandomRotation(0.1), layers.RandomZoom(0.1)])
    for filters in (16, 32, 64):
        network.add(layers.Conv2D(filters, 3, padding="same"))
        network.add(layers.Activation("relu"))
        network.add(layers.MaxPooling2D())
    network.add(layers.Flatten())
    network.add(layers.Dropout(0.3))
    network.add(layers.Dense(64, activation="relu"))
    network.add(layers.Dropout(0.3))
    network.add(layers.Dense(len(CLASSES), activation="softmax"))
    return network


def load_network(path):
    """Read the saved network. If this Keras cannot read the layers, build them here and read only the weights."""
    try:
        return keras.saving.load_model(path, compile=False), "loaded as it was saved"
    except Exception:
        network = build_cnn()
        network.load_weights(path)
        return network, "layers built from code, saved weights loaded"


if not MODEL_FILE.exists():
    raise SystemExit(f"The network file is missing: {MODEL_FILE}\nIt is made by the tomato part (B2) of Day5_project_trackB.ipynb: run that notebook first.")

model, how_loaded = load_network(MODEL_FILE)
model_lock = threading.Lock()               # one photograph at a time goes through the network

fixed_input = np.linspace(0, 1, SIZE * SIZE * 3, dtype="float32").reshape(1, SIZE, SIZE, 3)
fingerprint = model(fixed_input, training=False).numpy()[0]
print(f"network: {MODEL_FILE.name} ({how_loaded}), Keras {keras.__version__}")
print("output for the fixed input:", " ".join(f"{value:.4f}" for value in fingerprint))
if MODEL_FILE.name in EXPECTED:
    same = np.allclose(fingerprint, EXPECTED[MODEL_FILE.name], atol=0.001)
    print("expected:                  ", " ".join(f"{value:.4f}" for value in EXPECTED[MODEL_FILE.name]),
          "  -> the same network" if same else "  -> DIFFERENT: do not use this page")


# ── from a photograph to an answer ────────────────────────────────────────────────────────────────────
def prepare(photo):
    """A photograph of any size -> the 64 x 64 image with values 0 to 1 that the network expects."""
    photo = ImageOps.exif_transpose(photo).convert("RGB")           # upright, three colour channels
    side = min(photo.size)
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    square = photo.crop((left, top, left + side, top + side))       # the largest square in the centre
    return np.asarray(square.resize((SIZE, SIZE)), dtype="float32") / 255


def classify(data):
    """The bytes of an image file -> what the page shows. Raises ValueError if the bytes are not an image."""
    try:
        image = prepare(Image.open(io.BytesIO(data)))
    except Exception as problem:
        raise ValueError("This file could not be read as a photograph.") from problem
    with model_lock:
        chances = model(image[None], training=False).numpy()[0]
    best = int(chances.argmax())
    seen = io.BytesIO()
    Image.fromarray(np.uint8(255 * image)).save(seen, format="PNG")
    return {"sure": bool(chances[best] >= THRESHOLD), "best": CLASSES[best], "confidence": round(float(chances[best]), 3),
            "threshold": THRESHOLD, "probabilities": {name: round(float(chance), 3) for name, chance in zip(CLASSES, chances)},
            "seen": "data:image/png;base64," + base64.b64encode(seen.getvalue()).decode()}


# ── the web service ───────────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Tomato leaf page (teaching demonstration)", version="1.0", docs_url=None, redoc_url=None)


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE


@app.get("/health")
def health():
    return {"service": app.title, "network": MODEL_FILE.name, "classes": CLASSES, "threshold": THRESHOLD, "keras": keras.__version__}


@app.post("/classify")
async def classify_photo(request: Request):
    """The body of the request is the image file itself (JPEG or PNG)."""
    data = bytearray()
    async for piece in request.stream():                            # stop reading as soon as it is too large
        data.extend(piece)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "The photograph is too large (more than 12 MB).")
    if not data:
        raise HTTPException(400, "No photograph was sent.")
    try:
        return await run_in_threadpool(classify, bytes(data))
    except ValueError as problem:
        raise HTTPException(400, str(problem))


@app.get("/qr", response_class=HTMLResponse)
def qr_page():
    return QR_PAGE


@app.get("/qr.svg")
def qr_picture(address: str):
    """A QR code of the address the page was opened with, for the projector. Needs: pip install qrcode"""
    if not address.startswith(("http://", "https://")) or len(address) > 200:
        raise HTTPException(400, "Not a web address.")
    try:
        import qrcode
        import qrcode.image.svg
    except ImportError:
        raise HTTPException(404, "The package qrcode is not installed. Type: pip install qrcode")
    picture = io.BytesIO()
    qrcode.make(address, image_factory=qrcode.image.svg.SvgPathImage, box_size=20).save(picture)
    return Response(picture.getvalue(), media_type="image/svg+xml")


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tomato leaf classifier (teaching demonstration)</title>
<link rel="icon" href="data:,">
<style>
  :root { --ink: #1c2b22; --soft: #5b6b61; --leaf: #2f7d4f; --pale: #eef5f0; --warn: #8a5a00; --warnpale: #fff6df; --line: #d5e0d8; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 17px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif; color: var(--ink); background: #fff; }
  main { max-width: 560px; margin: 0 auto; padding: 20px 16px 40px; }
  h1 { font-size: 1.45rem; line-height: 1.2; margin: 0 0 6px; }
  p { margin: 8px 0; }
  .soft { color: var(--soft); font-size: 0.93rem; }
  .warning { background: var(--warnpale); color: var(--warn); border-radius: 10px; padding: 10px 14px; margin: 14px 0; font-size: 0.95rem; }
  .choose { display: block; width: 100%; text-align: center; background: var(--leaf); color: #fff; font-size: 1.1rem; font-weight: 600;
            padding: 16px; border-radius: 12px; cursor: pointer; margin: 16px 0 6px; }
  .choose:focus-within { outline: 3px solid #9fd3b4; }
  input[type=file] { position: absolute; opacity: 0; width: 1px; height: 1px; }
  #status { min-height: 1.5em; color: var(--soft); }
  #result { display: none; border: 1px solid var(--line); border-radius: 12px; padding: 14px; margin-top: 10px; }
  #verdict { font-size: 1.3rem; font-weight: 700; margin: 0 0 2px; }
  #verdict.unsure { color: var(--warn); }
  .bar { display: grid; grid-template-columns: 11em 1fr 3.2em; align-items: center; gap: 8px; margin: 7px 0; font-size: 0.95rem; }
  .track { background: var(--pale); border-radius: 6px; height: 14px; overflow: hidden; }
  .fill { background: var(--leaf); height: 100%; width: 0; transition: width .3s; }
  .number { text-align: right; font-variant-numeric: tabular-nums; }
  .pictures { display: flex; gap: 12px; margin-top: 14px; }
  .pictures figure { margin: 0; flex: 1; }
  .pictures img { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 8px; border: 1px solid var(--line); background: var(--pale); }
  #seen { image-rendering: pixelated; }
  figcaption { font-size: 0.85rem; color: var(--soft); margin-top: 4px; }
</style>
</head>
<body>
<main>
  <h1>Tomato leaf classifier</h1>
  <p class="soft">A teaching demonstration &middot; ITLML801, Lab 9</p>
  <p>Photograph <strong>one tomato leaf</strong>, close enough that the leaf fills the picture, or lay it on a plain surface. Not on bare soil.</p>
  <div class="warning"><strong>This is not a diagnosis.</strong> The network was trained on 480 laboratory photographs of single leaves. It was never tested on
    photographs taken in a field or with a telephone, and it may have learned the background of a photograph series, not the disease. It knows four answers and will choose one of them for anything you show it.</div>

  <label class="choose">Take or choose a photograph<input id="file" type="file" accept="image/*"></label>
  <p id="status" role="status" aria-live="polite"></p>

  <section id="result" aria-live="polite">
    <p id="verdict"></p>
    <p id="detail" class="soft"></p>
    <div id="bars"></div>
    <div class="pictures">
      <figure><img id="photo" alt="Your photograph"><figcaption>Your photograph (centre square)</figcaption></figure>
      <figure><img id="seen" alt="The 64 by 64 pixel image given to the network"><figcaption>What the network sees: 64 &times; 64 pixels</figcaption></figure>
    </div>
  </section>

  <p class="soft" style="margin-top:22px">The photograph is sent to the computer that serves this page, classified there and not stored.</p>
</main>
<script>
const names = {early_blight: "early blight", healthy: "healthy", late_blight: "late blight", leaf_mold: "leaf mold"};
const $ = id => document.getElementById(id);

async function shrink(file) {
  // A telephone photograph has several megabytes. Send a small upright JPEG instead: the network uses 64 x 64 pixels anyway.
  try {
    const picture = await createImageBitmap(file, {imageOrientation: "from-image"});
    const scale = Math.min(1, 640 / Math.max(picture.width, picture.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(picture.width * scale);
    canvas.height = Math.round(picture.height * scale);
    canvas.getContext("2d").drawImage(picture, 0, 0, canvas.width, canvas.height);
    const small = await new Promise(done => canvas.toBlob(done, "image/jpeg", 0.9));
    return small || file;
  } catch (problem) {
    return file;                      // an old browser: send the file as it is
  }
}

$("file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  $("status").textContent = "Sending the photograph…";
  $("result").style.display = "none";
  try {
    const body = await shrink(file);
    const response = await fetch("classify", {method: "POST", body: body, headers: {"Content-Type": "application/octet-stream"}});
    const answer = await response.json();
    if (!response.ok) throw new Error(answer.detail || "The service refused the photograph.");
    show(answer, body);
    $("status").textContent = "";
  } catch (problem) {
    $("status").textContent = "It did not work: " + problem.message;
  }
  event.target.value = "";            // so that the same photograph can be chosen again
});

function show(answer, body) {
  const verdict = $("verdict");
  if (answer.sure) {
    verdict.textContent = "Answer: " + names[answer.best];
    verdict.className = "";
    $("detail").textContent = "confidence " + answer.confidence.toFixed(2);
  } else {
    verdict.textContent = "Not sure";
    verdict.className = "unsure";
    $("detail").textContent = "The highest probability is " + answer.confidence.toFixed(2) + " (" + names[answer.best] + "), below " +
      answer.threshold + ". Show this leaf to an agronomist.";
  }
  $("bars").innerHTML = "";
  for (const [name, chance] of Object.entries(answer.probabilities)) {
    const row = document.createElement("div");
    row.className = "bar";
    row.innerHTML = '<span></span><span class="track"><span class="fill" style="display:block"></span></span><span class="number"></span>';
    row.children[0].textContent = names[name];
    row.children[2].textContent = chance.toFixed(2);
    $("bars").appendChild(row);
    requestAnimationFrame(() => { row.querySelector(".fill").style.width = (100 * chance) + "%"; });
  }
  $("photo").src = URL.createObjectURL(body);
  $("seen").src = answer.seen;
  $("result").style.display = "block";
}
</script>
</body>
</html>
"""

QR_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Open the leaf page on your telephone</title>
<link rel="icon" href="data:,">
<style>
  body { margin: 0; font: 20px/1.4 system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif; color: #1c2b22; text-align: center; padding: 3vh 4vw; }
  h1 { font-size: 1.6rem; margin: 0 0 1vh; }
  img { width: min(70vh, 90vw); height: min(70vh, 90vw); }
  #address { font-size: 1.5rem; font-weight: 600; word-break: break-all; margin: 1vh 0; }
  #hint { color: #8a5a00; }
</style>
</head>
<body>
  <h1>Scan to open the leaf page</h1>
  <img id="code" alt="QR code of the address of this page">
  <p id="address"></p>
  <p id="hint"></p>
<script>
  const address = location.origin + "/";
  document.getElementById("address").textContent = address;
  const code = document.getElementById("code");
  code.onerror = () => { code.style.display = "none";
    document.getElementById("hint").textContent = "No QR code: on the trainer's computer, type  pip install qrcode  and start the page again. The address above works without it."; };
  code.src = "qr.svg?address=" + encodeURIComponent(address);
  if (["127.0.0.1", "localhost"].includes(location.hostname))
    document.getElementById("hint").textContent = "This is the address of this computer only. Open this page through the public address or the network address, and the code will lead there.";
</script>
</body>
</html>
"""


# ── start ─────────────────────────────────────────────────────────────────────────────────────────────
def network_address():
    """The address of this computer on the local network, or None."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))                    # nothing is sent; this only asks which address would be used
            return probe.getsockname()[0]
    except OSError:
        return None


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="A web page in front of the tomato-leaf network of Day 5.")
    parser.add_argument("--lan", action="store_true", help="let the other computers and telephones on the same network open the page")
    parser.add_argument("--port", type=int, default=8010)
    options = parser.parse_args()

    print(f"\nThe page:            http://127.0.0.1:{options.port}")
    if options.lan:
        print(f"On the same network: http://{network_address() or 'ADDRESS-OF-THIS-COMPUTER'}:{options.port}")
    else:
        print("Only this computer can open it. For the room, add --lan; for a public address, a tunnel (Lab 9, Part 3).")
    print("Stop with Ctrl + C.\n")
    uvicorn.run(app, host="0.0.0.0" if options.lan else "127.0.0.1", port=options.port)      # prints one line per request
