"""Run inside the job's restricted filesystem with the stock local code provider."""

import asyncio
import json
import os
import sys
from contextlib import redirect_stdout
from collections import Counter
from unittest.mock import patch

from agent.stirrup_agent import runner


async def check_tools(agent):
    code = agent._build_code_provider()
    async with code:
        result = await code.run_command("python -c 'print(6 * 7)'")
        if result.exit_code != 0 or result.stdout.strip() != "42":
            raise RuntimeError("Stirrup Python execution check failed")
        async with agent._build_mcp_provider(exec_env=code).connect() as provider:
            domains = Counter(tool.name.split("__", 1)[0] for tool in provider.get_all_tools())
            if set(domains) != set(agent._server_paths):
                raise RuntimeError(f"Incomplete MCP registration: {sorted(domains)}")
    return {"python_result": 42, "registered_tools": domains}


def main():
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr), patch.object(runner, "AGENT_SYSTEM_PROMPT", request["prompt"]):
        agent = runner.StirrupAgentRunner(model=os.environ["STIRRUP_MODEL"],
                                          code_enabled=True, code_backend="local",
                                          workspace_dir="/tmp", temperature=0)
        if request.get("check_tools"):
            response = asyncio.run(check_tools(agent))
        else:
            result = asyncio.run(agent.run(request["question"]))
            calls = Counter(call.name for call in result.trajectory.all_tool_calls)
            response = {"answer": result.answer, "tool_calls": calls}
    print(json.dumps(response))


if __name__ == "__main__":
    main()
