"""Run inside the job's restricted filesystem with the stock local code provider."""

import asyncio
import json
import os
import sys
from contextlib import redirect_stdout
from collections import Counter
from unittest.mock import patch

from agent.stirrup_agent import runner


def main():
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr), patch.object(runner, "AGENT_SYSTEM_PROMPT", request["prompt"]):
        agent = runner.StirrupAgentRunner(model=os.environ["STIRRUP_MODEL"],
                                          code_enabled=True, code_backend="local",
                                          workspace_dir="/tmp", temperature=0)
        result = asyncio.run(agent.run(request["question"]))
    calls = Counter(call.name for call in result.trajectory.all_tool_calls)
    print(json.dumps({"answer": result.answer, "tool_calls": calls}))


if __name__ == "__main__":
    main()
