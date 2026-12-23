"""复现：面试进行中切换到其他 Agent，聊天区是否残留面试内容。"""
import asyncio
import json
import pathlib
import subprocess
import time

import requests
import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9344
PROFILE = pathlib.Path(__file__).parent / "cdp_profile2"
URL = "http://127.0.0.1:8000/chat"


def launch_chrome():
    args = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
            "--disable-extensions", f"--remote-debugging-port={PORT}",
            f"--user-data-dir={PROFILE}", URL]
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def main():
    proc = launch_chrome()
    try:
        ws_url = None
        for _ in range(60):
            try:
                pages = requests.get(f"http://127.0.0.1:{PORT}/json", timeout=1).json()
                for p in pages:
                    if p.get("type") == "page" and "/chat" in p.get("url", ""):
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
                            d = res["exceptionDetails"]
                            return "EXCEPTION: " + str(d.get("exception", {}).get("description") or d.get("text"))[:300]
                        return res.get("result", {}).get("value")

            for _ in range(40):
                if await ev("document.readyState") == "complete":
                    break
                await asyncio.sleep(0.2)

            print("code version (has loadingAgentMap):", await ev("typeof loadingAgentMap !== 'undefined'"))

            # 进入面试 Agent，触发"开始面试"
            await ev("document.querySelector('[data-agent=\"interview\"]').click()")
            await ev("document.getElementById('chatInput').value='开始一场模拟面试'; sendMessage()")
            print("waiting for interview to start...")
            for _ in range(40):
                body = await ev("document.getElementById('chatMessages').innerText")
                if body and "面试" in str(body) and ("第 1 题" in str(body) or "共 " in str(body)):
                    break
                await asyncio.sleep(0.5)
            print("interview content present:", "面试" in str(await ev("document.getElementById('chatMessages').innerText")))
            print("messages count:", await ev("messages.length"))

            # 切换到培训考核
            await ev("document.querySelector('[data-agent=\"exam\"]').click()")
            await asyncio.sleep(0.5)
            print("--- after switch to exam ---")
            print("currentAgent:", await ev("currentAgent"))
            print("title:", await ev("document.getElementById('chatTitle').textContent"))
            print("messages count:", await ev("messages.length"))
            body = await ev("document.getElementById('chatMessages').innerText")
            print("chat body has interview content:", "面试" in str(body) or "候选人" in str(body))
            print("chat body snippet:", str(body)[:200].replace("\n", " "))

            # 再等 3 秒看是否有延迟回调写回
            await asyncio.sleep(3)
            body2 = await ev("document.getElementById('chatMessages').innerText")
            print("--- after 3s ---")
            print("messages count:", await ev("messages.length"))
            print("chat body has interview content:", "面试" in str(body2) or "候选人" in str(body2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


asyncio.run(main())
