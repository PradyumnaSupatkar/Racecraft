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
import struct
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


def mp4(samples, avcc):
    """A plain MP4 around H.264 samples [(is key frame, bytes)], every frame shown for exactly 1/FPS s."""
    u32, u16 = (lambda *v: struct.pack(f">{len(v)}I", *v)), (lambda *v: struct.pack(f">{len(v)}H", *v))
    box = lambda t, *p: u32(8 + sum(map(len, p))) + t + b"".join(p)  # noqa: E731
    n, unit = len(samples), u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)
    ftyp = box(b"ftyp", b"isom", u32(512), b"isomiso2avc1mp41")
    avc1 = box(b"avc1", bytes(6), u16(1), bytes(16), u16(W, H), u32(0x480000, 0x480000, 0), u16(1), bytes(32), u16(24, 0xFFFF), box(b"avcC", avcc))

    def moov(start):
        stbl = box(b"stbl", box(b"stsd", u32(0, 1), avc1), box(b"stts", u32(0, 1, n, 1)),
                   box(b"stss", u32(0, sum(k for k, _ in samples), *[i + 1 for i, (k, _) in enumerate(samples) if k])),
                   box(b"stsc", u32(0, 1, 1, n, 1)), box(b"stsz", u32(0, 0, n, *[len(x) for _, x in samples])), box(b"stco", u32(0, 1, start)))
        minf = box(b"minf", box(b"vmhd", u32(1, 0, 0)), box(b"dinf", box(b"dref", u32(0, 1), box(b"url ", u32(1)))), stbl)
        mdia = box(b"mdia", box(b"mdhd", u32(0, 0, 0, FPS, n), u16(0x55C4, 0)), box(b"hdlr", u32(0, 0), b"vide", bytes(12), b"video\0"), minf)
        tkhd = box(b"tkhd", u32(3, 0, 0, 1, 0, n, 0, 0), u16(0, 0, 0, 0), unit, u32(W << 16, H << 16))
        mvhd = box(b"mvhd", u32(0, 0, 0, FPS, n, 0x10000), u16(0x100, 0), u32(0, 0), unit, bytes(24), u32(2))
        return box(b"moov", mvhd, box(b"trak", tkhd, mdia))
    return ftyp + moov(len(ftyp) + len(moov(0)) + 8) + box(b"mdat", *[x for _, x in samples])


async def encode(tab, n, frames_url, out, mbps):
    """Encode the frames with Chrome's H.264 encoder, one by one, so none can be dropped."""
    await tab.call("Page.navigate", url=f"{frames_url}/blank.html")
    await asyncio.sleep(1)
    r = await tab.js(f"""
      const parts = [], meta = []; let desc = null, bad = null;
      const e = new VideoEncoder({{ error: (x) => bad = x, output: (c, m) => {{ const b = new Uint8Array(c.byteLength); c.copyTo(b); parts.push(b);
        meta.push([c.type === 'key', b.length, c.timestamp]); if (m.decoderConfig?.description) desc = new Uint8Array(m.decoderConfig.description.slice(0)); }} }});
      e.configure({{ codec: 'avc1.640028', width: {W}, height: {H}, framerate: {FPS}, bitrate: {mbps}e6, latencyMode: 'quality', avc: {{ format: 'avc' }} }});
      for (let i = 0; i < {n}; i++) {{
        const b = await createImageBitmap(await (await fetch(String(i).padStart(5, '0') + '.jpg')).blob());
        const f = new VideoFrame(b, {{ timestamp: Math.round(i * 1e6 / {FPS}) }}); e.encode(f, {{ keyFrame: i % {2 * FPS} === 0 }}); f.close(); b.close();
        while (e.encodeQueueSize > 4) await new Promise((k) => setTimeout(k, 2));
        if (bad) throw bad;
      }}
      await e.flush(); if (bad) throw bad;
      const b64 = async (x) => (await new Promise((k) => {{ const f = new FileReader(); f.onload = () => k(f.result); f.readAsDataURL(new Blob(x)); }})).split(',')[1];
      return {{ meta, desc: await b64([desc]), data: await b64(parts) }};""")
    data, samples, p = base64.b64decode(r["data"]), [], 0
    assert len(r["meta"]) == n and all(b[2] > a[2] for a, b in zip(r["meta"], r["meta"][1:])), "frames missing or out of order"
    for key, size, _ in r["meta"]:
        samples.append((key, data[p:p + size]))
        p += size
    with open(out + ".mp4", "wb") as f:
        f.write(mp4(samples, base64.b64decode(r["desc"])))
    print(f"{out}.mp4: {os.path.getsize(out + '.mp4') / 1e6:.1f} MB, {n} frames, {n / FPS:.1f} s")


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
                for tag, mbps in (("", 12), ("_small", 1.6)):
                    await encode(tab, n, "http://127.0.0.1:8794", os.path.join(media, "racecraft_live_training" + tag), mbps)
    finally:
        chrome.terminate()
        server.terminate()
        await asyncio.sleep(1)
        shutil.rmtree(prof, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
