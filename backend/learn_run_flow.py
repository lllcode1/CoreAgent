"""离线单步演示。运行 python learn_run_flow.py，可加 --deny 走拒绝分支。"""
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kore_next.agent import ModelClient, ModelReply
from kore_next.application import Application
from kore_next.config import Settings


async def demo(root: Path, deny: bool):
    # 只在临时工作区中读写，退出后删除演示数据。
    settings = Settings(data_dir=root / "data", workspace_dir=root / "workspace",
                        user_skills_dir=root / "skills", api_key="", computer_enabled=False,
                        memory_embedding_model="", memory_embedding_api_key="", max_steps=6,
                        benchmark_container=False)
    app = Application(settings)
    rpc = app.methods()
    approvals = asyncio.Queue()
    logged = asyncio.Event()
    steps = []

    async def display(method, event):
        if method == "approval.required":
            approvals.put_nowait(event)
        if method == "agent.event":
            print("  event", event.get("sequence"), event.get("type"))
            if event.get("type") == "approval_requested":
                logged.set()

    async def scripted_model(client, messages, *args, **kwargs):
        # 只替换模型推理。下一步使用上一步真实的工具返回值。
        n = len(steps) + 1
        steps.append([m["role"] for m in messages])
        print("STEP", n, " -> ".join(steps[-1]))
        calls, answer = [], ""
        if n == 1:
            calls = [dict(id="read", name="read_file", arguments={"path": "scores.json"})]
        elif n == 2:
            scores = json.loads(messages[-1]["content"])
            content = f"Average = {sum(scores) / len(scores):.1f}"
            calls = [dict(id="write", name="write_file",
                          arguments={"path": "report.txt", "content": content})]
        elif n == 3:
            answer = messages[-1]["content"]
        else:
            raise AssertionError("Unexpected model call")
        print("  reply", calls or answer)
        return ModelReply(content=answer, reasoning=None, tool_calls=calls, usage={})

    app.broadcast = display
    with patch.object(ModelClient, "complete", scripted_model):
        await app.start()
        try:
            workspace = settings.workspace_dir
            workspace.mkdir(exist_ok=True)
            (workspace / "scores.json").write_text("[70, 80, 90]", encoding="utf-8")
            report = workspace / "report.txt"
            conv = (await rpc["conversation.create"]({}))["conversation"]
            task = asyncio.create_task(rpc["conversation.send"]({
                "conversation_id": conv["id"], "mode": "normal",
                "content": "Read scores.json and write the average to report.txt."}))
            wait = asyncio.create_task(approvals.get())
            done, _ = await asyncio.wait([task, wait], timeout=10, return_when=asyncio.FIRST_COMPLETED)
            if wait not in done:
                wait.cancel()
                if task.done():
                    await task
                raise RuntimeError("Expected a write approval")
            approval = wait.result()
            await asyncio.wait_for(logged.wait(), timeout=5)
            assert approval["tool_name"] == "write_file" and not report.exists()
            print("  pending", approval["arguments"], "file exists?", report.exists())
            action = "approval.deny" if deny else "approval.approve"
            print("  simulated user:", action)
            await rpc[action]({"approval_id": approval["id"], "scope": "once"})
            result = await asyncio.wait_for(task, timeout=10)
            rid = result["run"]["id"]
            print("RPC result:", result["run"]["status"], result["content"])
            if app.background_tasks:
                await asyncio.gather(*list(app.background_tasks))
            trace = await rpc["trace.get"]({"run_id": rid})
            cp = (await app.checkpoints.get(rid))["state"]
            print("trace steps:", trace["trace"]["steps"], "checkpoint next_step:", cp["next_step"])
            print("report.txt:", report.read_text(encoding="utf-8") if report.exists() else "(absent)")
            assert len(steps) == 3 and report.exists() == (not deny)
            if not deny:
                assert report.read_text(encoding="utf-8") == "Average = 80.0"
        finally:
            await app.close()


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        asyncio.run(demo(Path(temp), "--deny" in sys.argv))
