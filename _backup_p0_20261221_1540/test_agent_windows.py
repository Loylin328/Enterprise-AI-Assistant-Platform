"""真实 Chrome 验证：每个 Agent 独立聊天窗口，切换保留，刷新重置。"""
import asyncio
import json
import pathlib
import subprocess

import requests
import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9344
PROFILE = pathlib.Path(__file__).parent / "cdp_profile_windows"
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
                            det = res["exceptionDetails"]
                            desc = det.get("exception", {}).get("description") or det.get("text")
                            return "EXCEPTION: " + str(desc)[:400]
                        return res.get("result", {}).get("value")

            for _ in range(60):
                if await ev("document.readyState") == "complete":
                    break
                await asyncio.sleep(0.2)

            print("diag title:", await ev("document.title"),
                  "url:", await ev("location.href"),
                  "typeof messages:", await ev("typeof messages"),
                  "typeof switchAgent:", await ev("typeof switchAgent"),
                  "scripts:", await ev("document.scripts.length"))

            results = []

            def check(name, ok, detail=""):
                results.append(ok)
                print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

            # QA 窗口写两条消息
            await ev("addMessage('user','QA问题：年假多少天'); addMessage('assistant','QA回答：5天')")
            check("qa messages added", await ev("messages.length") == 2)

            # 切到 exam，应为空并显示 exam 欢迎页
            await ev("document.querySelector('[data-agent=\"exam\"]').click()")
            exam_welcome = await ev("(document.getElementById('welcomeTitle')||{}).textContent")
            check("exam window empty", await ev("messages.length") == 0,
                  f"welcome={exam_welcome}")
            await ev("addMessage('user','考试题提交'); addMessage('assistant','得分 88')")

            # 切回 QA，消息应保留
            await ev("document.querySelector('[data-agent=\"qa\"]').click()")
            qa_len = await ev("messages.length")
            qa_first = await ev("messages[0].content")
            check("qa messages preserved", qa_len == 2 and "年假" in str(qa_first),
                  f"len={qa_len} first={qa_first}")

            # 再切回 exam，消息也应保留
            await ev("document.querySelector('[data-agent=\"exam\"]').click()")
            ex_len = await ev("messages.length")
            ex_first = await ev("messages[0].content")
            check("exam messages preserved", ex_len == 2 and "考试" in str(ex_first),
                  f"len={ex_len} first={ex_first}")

            # 切到 interview 再切回，QA 仍保留
            await ev("document.querySelector('[data-agent=\"interview\"]').click()")
            await ev("document.querySelector('[data-agent=\"qa\"]').click()")
            check("qa preserved after third switch", await ev("messages.length") == 2)

            # 整页刷新后应重置为 QA 空窗口
            await ev("location.reload()")
            await asyncio.sleep(1.0)
            for _ in range(60):
                if await ev("document.readyState") == "complete" and await ev("typeof messages !== 'undefined'"):
                    break
                await asyncio.sleep(0.2)
            check("reload resets all windows", await ev("messages.length") == 0,
                  f"agent={await ev('currentAgent')} len={await ev('messages.length')}")

            print("RESULT:", "ALL PASS" if all(results) else "FAILED")
    finally:
        proc.terminate()


if __name__ == "__main__":
    asyncio.run(main())
