"""Record the racing demo: six cars from the grid, an overtake, and where the AI overtakes against real races.

  python record_demo.py [--check]

Films the viewer's recorded races (viewer/data/grid6_3) and the Overtakes mode (viewer/data/compare) frame by
frame in headless Chrome, with the machinery of record_clip.py. Every car on screen is a recorded race; the numbers
in the captions come from reports/compare.json and reports/air.json. Writes media/racecraft_demo(.mp4, _small.mp4)."""
import argparse
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request

import websockets

from record_clip import CHROME, FPS, H, PORT, STYLE, W, Tab, encode

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = "http://127.0.0.1:8795"
DISCLAIMER = ("Unofficial project, not affiliated with Formula 1, the FIA or any team. Circuit maps: TUMFTM racetrack-database "
              "(LGPL-3.0). Real overtakes derived from OpenF1 (openf1.org), CC BY-NC-SA 4.0.")


def scenes():
    cmp, air = (json.load(open(os.path.join(ROOT, "reports", f))) for f in ("compare.json", "air.json"))
    sim, rule = cmp["mean_distance"]["simulator"], min(cmp["mean_distance"]["even"], cmp["mean_distance"]["straights"])
    lo, hi = cmp["interval_95"]
    tow = 1 - air["no_tow"]["passes_per_race"] / air["full"]["passes_per_race"]
    wash = air["no_wash"]["passes_per_race"] / air["full"]["passes_per_race"]
    race = "?race=6&laps=3&track=Sakhir"
    # (kind, url, seconds, start time or None to carry on, car, camera, caption, small caption)
    return [
        ("card", None, 4.0, "<h2>Racecraft</h2><p>AI drivers that taught themselves to drive.<br>Now they race.</p>"),
        ("race", race, 9.0, 2.0, 5, "heli", "Six AI drivers, a standing start.", "Nobody showed them a racing line or a real race."),
        ("race", race, 6.0, 15.5, 3, "chase", "Every 0.2 s each car plays out 14 moves", "and takes the best: brake early, go round the outside, stay behind."),
        ("race", race, 6.0, 16.0, 3, "heli", "Lap 1, turn 1: Car 4 from last to second.", "A recorded race, nothing staged: 16 overtakes in 3 laps."),
        ("race", race, 6.0, 188.0, 0, "heli", "Lap 3, turn 1.", "In these races slipstream and DRS are set stronger than real, for more overtaking."),
        ("cmp", "?overtakes&track=Sakhir", 6.0, "Do they overtake where real drivers do?",
         "Orange: 38 real races, 2023 to 2025. Blue: the AI drivers. Bahrain.", "bottom:48px; top:auto"),
        ("cmp", "?overtakes&track=Spa", 5.0, "Not everywhere.", "At Spa the AI does more than half of its passing into the last chicane. Real drivers: 5%.", "top:48px; bottom:auto"),
        ("card", None, 7.0,
         f"<h2>Closer than rules of thumb</h2><p>Over 10 circuits, the AI's overtaking places differ from real ones by {sim:.2f};"
         f" the better rule of thumb by {rule:.2f}<br><span class='s'>(95% interval of the difference {-hi:.2f} to {-lo:.2f};"
         f" test written down before it was run)</span></p>"
         f"<p>Without slipstream: {tow:.0%} fewer overtakes. Without dirty air: {wash:.1f} times as many.</p>"),
        ("card", None, 4.0, "<h2>Racecraft</h2><p class='u'>github.com/PradyumnaSupatkar/Racecraft</p>"),
    ]


EXTRA = """
#card .s { font-size:26px; color:#93a198 } #card h2 + p { margin-top:34px }
body.cmp #cap { left:auto; right:48px; max-width:720px } body.cmp #left, body.cmp .cmp-table { display:none !important }
"""


async def open_page(tab, url):
    await tab.call("Page.navigate", url=BASE + "/" + url)
    for _ in range(120):
        await asyncio.sleep(0.5)
        if await tab.js("return !!(window.racecraft && racecraft.doc)"):
            break
    else:
        raise RuntimeError("the viewer did not load " + url)
    await tab.js(f"""const st = document.createElement('style'); st.textContent = {json.dumps(STYLE + EXTRA)}; document.head.append(st);
      document.body.insertAdjacentHTML('beforeend', `<div id="cap"></div><div id="card"></div>`);
      racecraft.manual = true; racecraft.play = true; dispatchEvent(new Event('resize')); await document.fonts.ready;""")
    await asyncio.sleep(2)


async def record(tab, out, check):
    await tab.call("Page.enable")
    await tab.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
    k, page = 0, None

    async def shot():
        nonlocal k
        import base64
        r = await tab.call("Page.captureScreenshot", format="jpeg", quality=95)
        with open(os.path.join(out, f"{k:05d}.jpg"), "wb") as f:
            f.write(base64.b64decode(r["data"]))
        k += 1

    def repeat(times):          # a still scene: the same picture, frame after frame
        nonlocal k
        for _ in range(times):
            shutil.copyfile(os.path.join(out, f"{k - 1:05d}.jpg"), os.path.join(out, f"{k:05d}.jpg"))
            k += 1

    for sc in scenes():
        kind, url = sc[0], sc[1]
        if page is None or (url and url != page):
            await open_page(tab, url or "?race=6&laps=3&track=Sakhir")
            page = url or page
        frames = round(sc[2] * FPS)
        if kind == "card":
            await tab.js(f"const c = document.getElementById('card'); c.innerHTML = {json.dumps(sc[3] + '<p class=d>' + DISCLAIMER + '</p>')};"
                         "c.style.display = 'grid'; document.getElementById('cap').innerHTML = '';")
            await shot()
            repeat(0 if check else frames - 1)
        elif kind == "cmp":
            await tab.js(f"document.getElementById('card').style.display = 'none'; document.getElementById('cap').innerHTML = "
                         f"{json.dumps(sc[3])} + '<small>' + {json.dumps(sc[4])} + '</small>'; document.getElementById('cap').style.cssText = {json.dumps(sc[5])}; await new Promise(r => setTimeout(r, 1500));")
            await shot()
            repeat(0 if check else frames - 1)
        else:
            _, _, secs, t, car, cam, cap, small = sc
            await tab.js(f"document.getElementById('card').style.display = 'none'; const r = racecraft; {'' if t is None else f'r.t = {t};'}"
                         f"r.sel = {car}; r.cam = '{cam}'; r.rate = 1; r.snap = true;"
                         f"document.getElementById('cap').innerHTML = {json.dumps(cap)} + '<small>' + {json.dumps(small)} + '</small>';")
            for i in range(frames):
                await tab.js(f"racecraft.draw({1 / FPS}); return 1")
                if not check or i == frames * 2 // 3:
                    await shot()
        print(f"{kind} done, {k} frames", flush=True)
    return k


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="one still per scene, no video")
    a = ap.parse_args()
    out, media = os.path.join(ROOT, "runs", "demo"), os.path.join(ROOT, "media")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    os.makedirs(media, exist_ok=True)
    open(os.path.join(out, "blank.html"), "w").write("<body></body>")
    prof = tempfile.mkdtemp(prefix="racecraft_chrome_")
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    servers = [subprocess.Popen(["python", "-m", "http.server", p, "--bind", "127.0.0.1", "--directory", d], **quiet)
               for p, d in (("8795", os.path.join(ROOT, "viewer")), ("8794", out))]
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}", "--no-first-run",
                               "--hide-scrollbars", f"--window-size={W},{H}", "about:blank"], **quiet)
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
            n = await record(tab, out, a.check)
            if not a.check:
                for tag, mbps in (("", 12), ("_small", 1.6)):
                    await encode(tab, n, "http://127.0.0.1:8794", os.path.join(media, "racecraft_demo" + tag), mbps)
    finally:
        chrome.terminate()
        for s in servers:
            s.terminate()
        await asyncio.sleep(1)
        shutil.rmtree(prof, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
