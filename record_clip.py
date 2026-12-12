"""Record a demo clip of live mode from a training run, frame by frame, so it is smooth on a busy machine.

  python -m http.server 8793 --directory viewer      (and live.py, so there is a run to show)
  python record_clip.py [--track Montreal] [--check]

Uses headless Chrome with an empty profile: it draws each frame at a fixed time step, then encodes them.
Every car on screen is a real recording from the run; the captions' numbers are read from it."""
import argparse
import asyncio
import base64
import glob
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request

import websockets

ROOT = os.path.dirname(os.path.abspath(__file__))
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
W, H, FPS, PORT = 1920, 1080, 30, 9333
BASE = "http://localhost:8793"

STYLE = """
#bar, footer { display:none !important }
#left { width:340px; top:40px; left:48px; zoom:1.15 } #dash { right:48px !important; bottom:48px !important; zoom:1.2 }
#cap { position:fixed; left:48px; bottom:48px; max-width:1120px; padding:22px 30px; background:rgba(20,33,27,.92); color:#f4f6f0;
  border-radius:8px; font-size:40px; font-weight:700; line-height:1.18; letter-spacing:-.01em; z-index:8 }
#cap small { display:block; margin-top:8px; font-size:25px; font-weight:400; letter-spacing:0; color:#c9d4cc }
#cap:empty { display:none }
#card { position:fixed; inset:0; display:none; place-content:center; background:#14211b; color:#f4f6f0; z-index:9; padding:0 160px }
#card h2 { font-size:104px; letter-spacing:-.03em; line-height:1 } #card p { font-size:38px; margin-top:26px; color:#d5ded7 }
#card .u { font-size:30px; color:#7fd6a8 } #card .d { font-size:20px; margin-top:64px; color:#93a198 }
"""


def scenes(old, new):
    """(seconds, start time in the race or None to carry on, car, camera, caption, small caption, rate).
    old and new are two versions of the live data: (status, circuit file)."""
    s, cars = old[0], old[1]["cars"]
    first, last = cars[0], len(cars) - 1
    crash = (len(first["x"]) - 1) * 0.1 if first["off"] else 12
    mid = next((i for i, c in enumerate(cars) if c["iter"] == 60), 1)
    lap = cars[last]["cross"][0]
    return [
        (4.5, 0.0, last, "heli", "Nobody taught this AI to drive.", "Its only reward is moving forward. Leaving the track costs it.", 1),
        (5.5, max(0, crash - 3.4), 0, "chase", f"After {first['msteps']:.0f} million practice steps", "It misses the corner and runs off." if first["off"] else "It can barely keep it on the road.", 1),
        (5.5, 22.0, mid, "side", f"After {cars[mid]['msteps']:.0f} million", "It gets round, but slowly.", 1),
        (6.0, 30.0, last, "chase", f"After {s['msteps']:.0f} million", f"{s['minutes']:.0f} minutes of training on a laptop.", 1),
        (6.0, None, last, "onboard", "It found its own braking points and lines.", "It has never trained on this circuit.", 1),
        (6.0, lap - 4.0, last, "side", f"First lap: {int(lap // 60)}:{lap % 60:05.2f}", "Simulator time, not comparable with real drivers.", 1),
        ("swap", 5.5, 0.0, len(new[1]["cars"]) - 1, "heli", "Then the next version arrives, and it starts again.", "This view follows the training while it runs.", 1),
        ("card", 4.5),
    ]


class Tab:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method, **p):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": p}))
        while True:
            m = json.loads(await self.ws.recv())
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m["result"]

    async def js(self, code):
        r = await self.call("Runtime.evaluate", expression=f"(async()=>{{{code}}})()", awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("exception", {}).get("description", str(r)))
        return r["result"].get("value")


def live_data(track):
    d = os.path.join(ROOT, "viewer", "data", "live")
    return [json.load(open(os.path.join(d, f), encoding="utf-8")) for f in ("status.json", f"{track}.json")]


async def draw_frames(tab, track, old, new, out, check):
    await tab.call("Page.enable")
    await tab.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
    # the page sees the two saved versions, not whatever the trainer writes while we record
    await tab.call("Page.addScriptToEvaluateOnNewDocument", source="""
      window.DATA = %s; window.PICK = 0; const real = window.fetch;
      window.fetch = (u, o) => { u = String(u); const d = DATA[PICK];
        const hit = u.endsWith('live/status.json') ? { ...d[0], saved: Date.now() / 1000 } : u.includes('data/live/') ? d[1] : null;
        return hit ? Promise.resolve(new Response(JSON.stringify(hit))) : real(u, o); };""" % json.dumps([old, new]))
    await tab.call("Page.navigate", url=f"{BASE}/?live=1&track={track}")
    for _ in range(120):
        await asyncio.sleep(0.5)
        if await tab.js("return !!(window.racecraft && racecraft.doc)"):
            break
    await tab.js(f"""const st = document.createElement('style'); st.textContent = {json.dumps(STYLE)}; document.head.append(st);
      document.body.insertAdjacentHTML('beforeend', `<div id="cap"></div><div id="card"><h2>Racecraft</h2>
        <p>An AI that teaches itself to drive.<br>Next: racing each other.</p><p class="u">github.com/PradyumnaSupatkar/Racecraft</p>
        <p class="d">Unofficial project, not affiliated with Formula 1, the FIA or any team. Circuit maps: TUMFTM racetrack-database (LGPL-3.0).</p></div>`);
      racecraft.manual = true; racecraft.play = true; dispatchEvent(new Event('resize')); await document.fonts.ready;""")
    k = 0

    async def shot():
        nonlocal k
        path = os.path.join(out, f"{k:05d}.jpg")
        if not os.path.exists(path):        # already there when a stopped recording is resumed
            r = await tab.call("Page.captureScreenshot", format="jpeg", quality=95)
            with open(path + ".tmp", "wb") as f:
                f.write(base64.b64decode(r["data"]))
            os.replace(path + ".tmp", path)
        k += 1

    for sc in scenes(old, new):
        if sc[0] == "card":
            await tab.js("document.getElementById('card').style.display = 'grid'")
            secs = sc[1]
        else:
            if sc[0] == "swap":
                sc = sc[1:]
                await tab.js("PICK = 1; await racecraft.load(racecraft.doc.name); racecraft.status = DATA[1][0];"
                             "await new Promise(r => setTimeout(r, 4500));")
            secs, t, car, cam, cap, small, rate = sc
            await tab.js(f"const r = racecraft; {'' if t is None else f'r.t = {t};'} r.sel = {car}; r.cam = '{cam}'; r.rate = {rate}; r.snap = true;"
                         f"document.getElementById('cap').innerHTML = {json.dumps(cap)} + '<small>' + {json.dumps(small)} + '</small>';")
        frames = round(secs * FPS)
        for i in range(frames):
            if sc[0] != "card":
                await tab.js(f"racecraft.draw({1 / FPS}); return 1")
            if not check or i == frames * 2 // 3:
                await shot()
        print(f"scene done, {k} frames", flush=True)
    return k


async def encode(tab, n, frames_url, out):
    """Play the frames into Chrome's own H.264 recorder at the right pace."""
    await tab.call("Page.navigate", url=f"{frames_url}/blank.html")
    await asyncio.sleep(1)
    data = await tab.js(f"""
      const c = document.createElement('canvas'); c.width = {W}; c.height = {H}; const x = c.getContext('2d'); document.body.append(c);
      const get = async (i) => createImageBitmap(await (await fetch(String(i).padStart(5, '0') + '.jpg')).blob());
      const q = []; for (let i = 0; i < 30; i++) q.push(get(i)); x.drawImage(await q[0], 0, 0);
      const type = ['video/mp4;codecs=avc1.640028', 'video/mp4', 'video/webm;codecs=vp9'].find((t) => MediaRecorder.isTypeSupported(t));
      const s = c.captureStream(0), r = new MediaRecorder(s, {{ mimeType: type, videoBitsPerSecond: 14e6 }}), parts = [];
      r.ondataavailable = (e) => parts.push(e.data); const end = new Promise((k) => r.onstop = k); r.start();
      const t0 = performance.now(); let late = 0;
      for (let i = 0; i < {n}; i++) {{
        const b = await q[i % 30]; if (i + 30 < {n}) q[i % 30] = get(i + 30);
        const w = t0 + i * {1000 / FPS} - performance.now(); if (w > 0) await new Promise((k) => setTimeout(k, w)); else late = Math.max(late, -w);
        x.drawImage(b, 0, 0); b.close(); s.getVideoTracks()[0].requestFrame();
      }}
      await new Promise((k) => setTimeout(k, 60)); r.stop(); await end;
      const u = new Uint8Array(await new Blob(parts).arrayBuffer()); let t = ''; for (let i = 0; i < u.length; i += 32768) t += String.fromCharCode(...u.subarray(i, i + 32768));
      return {{ type, late, data: btoa(t) }};""")
    path = out + (".mp4" if "mp4" in data["type"] else ".webm")
    with open(path, "wb") as f:
        f.write(base64.b64decode(data["data"]))
    print(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB, {n / FPS:.1f} s, {data['type']}, worst frame {data['late']:.0f} ms late")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="Montreal")
    ap.add_argument("--check", action="store_true", help="one still per scene, no video")
    ap.add_argument("--keep", help="folder with old.json and new.json to film again, instead of the live data")
    ap.add_argument("--resume", action="store_true", help="with --keep: carry on a recording that was stopped")
    a = ap.parse_args()
    media = os.path.join(ROOT, "media")
    out = os.path.join(ROOT, "runs", "clip")
    if not a.resume:
        shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    os.makedirs(media, exist_ok=True)
    open(os.path.join(out, "blank.html"), "w").write("<body></body>")
    keep = a.keep or os.path.join(ROOT, "runs", "clip_data")
    if not a.keep:          # film two versions in a row from the run that is training now
        os.makedirs(keep, exist_ok=True)
        async def version(after):
            """The next saved version that finishes its lap on this circuit."""
            while True:
                d = live_data(a.track)
                if d[0]["iter"] == d[1]["iter"] > after and d[1]["cars"][-1]["cross"]:
                    return d
                await asyncio.sleep(1)
        old = await version(0)
        print("first version:", old[0]["iter"], "waiting for the next one", flush=True)
        new = await version(old[0]["iter"])
        for n, d in (("old", old), ("new", new)):
            json.dump(d, open(os.path.join(keep, n + ".json"), "w"))
    old, new = (json.load(open(os.path.join(keep, n + ".json"))) for n in ("old", "new"))
    prof = tempfile.mkdtemp(prefix="racecraft_chrome_")
    server = subprocess.Popen(["python", "-m", "http.server", "8794", "--bind", "127.0.0.1", "--directory", out],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}", "--no-first-run",
                               "--autoplay-policy=no-user-gesture-required", "--hide-scrollbars", f"--window-size={W},{H}", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            await asyncio.sleep(0.5)
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                break
            except OSError:
                pass
        url = next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"]
        async with websockets.connect(url, max_size=None, ping_interval=None) as ws:
            tab = Tab(ws)
            n = await draw_frames(tab, a.track, old, new, out, a.check)
            if not a.check:
                await encode(tab, n, "http://127.0.0.1:8794", os.path.join(media, "racecraft_live_training"))
    finally:
        chrome.terminate()
        server.terminate()
        await asyncio.sleep(1)
        shutil.rmtree(prof, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
