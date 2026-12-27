"""Run by the prepared Harbor's own Python: what its Pi class would do for a job file of Runner. Nothing is started.

The container is a stand-in that writes down each command and answers every one with success. So this shows the
invocation that Harbor makes. It shows nothing about Pi, Docker or a model.
"""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile

from harbor.agents.factory import AgentFactory
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.job.config import JobConfig


class StandIn:
    """The parts of an environment that an installed agent uses."""

    def __init__(self):
        self.commands, self.files, self.default_user, self.env_vars = [], {}, None, {}

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None, **_more):
        self.commands.append({"command": command, "env": dict(env or {})})
        return ExecResult(stdout="curl\n", stderr="", return_code=0)

    async def upload_file(self, source_path, target_path, **_more):
        self.files[str(target_path)] = Path(source_path).read_text()

    def __getattr__(self, name):
        raise AttributeError("the stand-in has no %s" % name)


async def main():
    job = JobConfig.model_validate(json.loads(Path(sys.argv[1]).read_text()))
    os.environ["OPENAI_API_KEY"] = sys.argv[2]
    with tempfile.TemporaryDirectory() as folder:
        agent = AgentFactory.create_agent_from_config(job.agents[0], logs_dir=Path(folder))
        world = StandIn()
        await agent.install(world)
        installed = len(world.commands)
        await agent.run("the task's own words", world, AgentContext())
    print(json.dumps({"name": agent.name(), "version": agent.version(), "install": world.commands[:installed], "run": world.commands[installed:], "files": world.files,
                      "compose": [str(path) for path in job.environment.extra_docker_compose], "retries": job.retry.max_retries}))


asyncio.run(main())
