---
noteId: "8eb58fc0fa0511f1947d87be7834a9d9"
tags: []

---

# leaf_page — the leaf network of Lab 6b behind a web page, on your own computer

The program of **Lab 9** (`labs/Lab9_guide.md` goes through it step by step). `leaf_page.py` is one program: it loads the repaired network
(`results/lab6b_cnn.keras`), and serves a small page on which anybody can take a photograph of a maize leaf
and read the answer of the network. The page runs on **your** computer. A *tunnel* can give it a public
address for the length of a lesson.

It needs nothing beyond the course installation (FastAPI, Uvicorn, Keras and Pillow are already there).

| File | What it is |
|---|---|
| `leaf_page.py` | the page and its service: `/` (the page), `/classify`, `/health`, `/qr` |
| `leaf_tools.py` | helper used by the Lab 9 notebook to check that the page is running |
| `../colab/leaf_demo_colab.ipynb` | the same network as a Gradio page on Google Colab (Lab 9, Part 4) |

## 1. Start the page

```
source /Users/longin/Documents/dev_projects/mininfra/DataAnalysis/.venv/bin/activate
cd /Users/longin/ML-ToT/leaf_page
python leaf_page.py
```

You should see, after a few seconds:

```
network: lab6b_cnn.keras (loaded as it was saved), Keras 3.15.1
output for the fixed input: 0.0128 0.0000 0.9867 0.0004
expected:                   0.0128 0.0000 0.9867 0.0004   -> the same network

The page:            http://127.0.0.1:8010
...
INFO:     Uvicorn running on http://127.0.0.1:8010 (Press CTRL+C to quit)
```

To check it from a second terminal: `curl http://127.0.0.1:8010/health` prints the name of the network.

Open `http://127.0.0.1:8010` in the browser of the same computer, choose one of the photographs in
`data/maize_leaves`, and check that an answer appears. Stop the program with **Ctrl + C**.

The second and third line are a check: the network gets a fixed input, and its output is compared with
the output on the computer where it was trained. If the program prints `DIFFERENT`, do not use the page.

## 2. The whole room, without internet

```
python leaf_page.py --lan
```

The program now prints a second address, such as `http://192.168.1.23:8010`. Every computer and telephone
on the **same network** (the same Wi-Fi) can open it. This is what `start_service.sh` does for the risk service in Lab 8, Part 3. macOS may ask once whether Python may accept incoming connections: click Allow.

## 3. A public address, through a tunnel

A tunnel is a small program on your computer that connects to a company on the internet and receives a
public `https` address in return. Whoever opens that address is led through the tunnel to your page. You
need no public IP address and you change nothing on the router. This example uses Cloudflare's
`cloudflared`, which needs no account for a temporary address.

Install it once, then open a **new** terminal and check it with `cloudflared --version`:

```
brew install cloudflared
```

Then, with the page running in one terminal (step 1, **without** `--lan`), open a second terminal and type:

```
cloudflared tunnel --url http://127.0.0.1:8010
```

After a few seconds `cloudflared` prints an address that ends in `trycloudflare.com`. That is the public
address of your page. Write `127.0.0.1` in the command, not `localhost`: on some computers `localhost` leads to another address, and the tunnel then finds nothing.

- The address works as long as both terminals stay open and the computer is awake.
- **Ctrl + C** in the `cloudflared` terminal closes the address at once.
- Every start gives a new address.

## 4. The address on the projector

Nobody wants to type `https://gentle-banana-forest-lamp.trycloudflare.com` into a telephone. Open

```
https://THE-PUBLIC-ADDRESS/qr
```

on the projector: it shows the address as a QR code. For the code, one small package is needed once:

```
pip install qrcode
```

Without it the `/qr` page shows the address in large letters only. With `--lan`, open
`http://ADDRESS-OF-THIS-COMPUTER:8010/qr` in the same way.

## 5. Your own network instead of the ready-made one

```
LEAF_MODEL=/Users/longin/ML-ToT/results/lab6b_my_cnn.keras python leaf_page.py
```

The check of step 1
then prints only your output, because no expected values are known for your file.

## What to say when you show it

- It is a **teaching demonstration**. The network was trained on 480 laboratory photographs and was never
  tested on photographs taken in a field or with a telephone (the model card of Lab 6b says so).
- Below a confidence of 0.7 the page says "Not sure" and names no disease: the rule of Lab 6b, Step 6.3.
- The network has four answers and no way to say "this is not a leaf". It answers for a hand or a table,
  often with high confidence. Try it.
- The page shows the 64 × 64 image that the network really receives. Look at it when an answer surprises
  you.

Things to try with the room, each one a stress test of Lab 6b done by hand: the same leaf on a dark table
and on paper; from close and from far; on the plant with other leaves behind it. Write down the cases in
which the page is confidently wrong: they are the beginning of the field test that the model card asks
for.

## What is open while the page runs, and what is not

- With `python leaf_page.py` alone, only your own computer can reach the page.
- With a tunnel, **everybody who has the address** can send photographs to your computer for as long as
  the tunnel runs. They reach this one program and nothing else on the computer. Close the tunnel when the
  lesson is over.
- A photograph is classified and forgotten. The program writes nothing to the disk. Its window shows one line per request, and nothing else is kept.
- The program refuses files larger than 12 MB and files that are not images. The page itself makes every
  photograph small before sending it, so a telephone photograph travels as about 100 kB.
- Some school and office networks block tunnels. Try it in the room, on the network of the room, before
  the lesson.

Compare with the risk service of Day 4. This program has an input check and a clear error, like
`app3_validated.py`. It has no log, no key and no monitoring, unlike `app5_logged.py`: nobody would notice
if its answers went wrong tomorrow. It lets a room feel what a deployed model is. It is not a deployment.

## If something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `The network file is missing` | `results/lab6b_cnn.keras` is not there (it is not in this folder). | Copy it into `results`, or use the network of Lab 5 for now: `LEAF_MODEL=/Users/longin/ML-ToT/results/lab5_cnn.keras python leaf_page.py` (step 5). The numbers of the Lab 9 guide then differ. |
| `-> DIFFERENT: do not use this page` | The network does not give the output it gave where it was trained. | Check that the file is the one from the course, and that the dataanalysis environment is active. |
| `address already in use` | Another program uses port 8010, perhaps a first copy of this one. | Find it with `lsof -nP -iTCP:8010 -sTCP:LISTEN` and stop it with **Ctrl + C** in its terminal, or start with `python leaf_page.py --port 8011` and use 8011 in the tunnel command too. |
| The tunnel address shows "Bad gateway" or error 502 | `cloudflared` runs, but it does not find the page. | Is `leaf_page.py` still running? Is the port in the tunnel command the same? Did you write `127.0.0.1`? |
| `cloudflared` is not recognised as a command | The terminal was opened before the installation, or `cloudflared` is not installed. | Open a new terminal; if it still fails, run `brew install cloudflared`. |
| A telephone on the same Wi-Fi cannot open the `--lan` address | The firewall of the computer, or a Wi-Fi that keeps its guests apart. | Allow Python in System Settings → Network → Firewall; or use the tunnel; or a telephone hotspot as the network of the room. |
| "It did not work: This file could not be read as a photograph." | The telephone sent a format that the program cannot read. | Take the photograph with the camera from the page itself, or choose a JPEG or PNG file. |
