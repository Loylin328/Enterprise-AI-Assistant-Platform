"""用真实 Chrome 通过 CDP 验证左侧 Agent 列表连续点击。"""
import asyncio
import json
import pathlib
import subprocess
import time

import requests
import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9333
PROFILE = pathlib.Path(__file__).parent / "cdp_profile"
PAGE = pathlib.Path(__file__).parent.parent / "app" / "static" / "index.html"
URL = "http://127.0.0.1:8000/chat"


def launch_chrome():
    args = [
        CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
        "--disable-extensions", f"--remote-debugging-port={PORT}",
        f"--user-data-dir={PROFILE}", URL,
    ]
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def main():
    proc = launch_chrome()
    try:
        ws_url = None
        for _ in range(60):
            try:
                pages = requests.get(f"http://127.0.0.1:{PORT}/json", timeout=1).json()
                for p in pages:
                    if p.get("type") == "page" and ("/chat" in p.get("url", "") or "index.html" in p.get("url", "")):
                        ws_url = p["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.3)
        if not ws_url:
            print("CDP page not found")
            return

        async with websockets.connect(ws_url, max_size=10_000_000) as ws:
            seq = 0

            async def ev(expr):
                nonlocal seq
                seq += 1
                await ws.send(json.dumps({
                    "id": seq, "method": "Runtime.evaluate",
                    "params": {"expression": expr, "returnByValue": True, "awaitPromise": True},
                }))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == seq:
                        res = msg.get("result", {})
                        if "exceptionDetails" in res:
                            det = res["exceptionDetails"]
                            desc = det.get("exception", {}).get("description") or det.get("text")
                            return "EXCEPTION: " + str(desc)[:400]
                        return res.get("result", {}).get("value")

            for _ in range(40):
                if await ev("document.readyState") == "complete":
                    break
                await asyncio.sleep(0.2)

            print("initial title:", await ev("document.getElementById('chatTitle').textContent"))
            print("switchAgent type:", await ev("typeof switchAgent"))
            print("has abort support:", await ev("typeof activeAbortController !== 'undefined'"))
            for agent in ["exam", "resume", "interview", "qa", "exam", "resume"]:
                await ev(f"document.querySelector('[data-agent=\"{agent}\"]').click()")
                title = await ev("document.getElementById('chatTitle').textContent")
                active = await ev("document.querySelector('.agent-item.active').dataset.agent")
                print(f"click {agent:10s} -> title={title} active={active}")

            # 模拟真实场景：发消息（触发 fetch）后立刻切换
            await ev("document.querySelector('[data-agent=\"qa\"]').click()")
            await ev("document.getElementById('chatInput').value='年假有多少天？'; sendMessage()")
            print("after send, isLoading:", await ev("isLoading"))
            await ev("document.querySelector('[data-agent=\"resume\"]').click()")
            print("switch after send -> title:", await ev("document.getElementById('chatTitle').textContent"),
                  "isLoading:", await ev("isLoading"))

            # 切回页面后欢迎页内容应跟随当前 Agent
            print("click interview result:", await ev("document.querySelector('[data-agent=\"interview\"]').click()"))
            print("welcome right after switch:", await ev("(document.getElementById('welcomeTitle') || {}).textContent"),
                  "messages:", await ev("messages.length"))
            print("welcomeScreen html:", str(await ev("(document.getElementById('welcomeScreen')||{}).innerHTML"))[:300])
            print("chatMessages html:", str(await ev("document.getElementById('chatMessages').innerHTML"))[:300])
            await ev("document.dispatchEvent(new Event('visibilitychange'))")
            print("welcome after tab-back:", await ev("(document.getElementById('welcomeTitle') || {}).textContent"),
                  "welcomeEl:", await ev("!!document.getElementById('welcomeScreen')"),
                  "messages:", await ev("messages.length"))

            # 聊天中切回页面不应清空消息
            await ev("document.querySelector('[data-agent=\"qa\"]').click()")
            await ev("document.getElementById('chatInput').value='测试消息'; sendMessage()")
            await asyncio.sleep(1)
            before = await ev("document.querySelectorAll('.message').length")
            await ev("document.dispatchEvent(new Event('visibilitychange'))")
            after = await ev("document.querySelectorAll('.message').length")
            print(f"messages kept on tab-back: before={before} after={after}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


asyncio.run(main())
