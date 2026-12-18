import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from resolveai.agent import Agent
from resolveai.inference import RuleBackend
from resolveai.policies import load_policies
from resolveai.seed_db import open_demo_db
from resolveai.tools import ToolContext


@pytest.fixture
def pol():
    return load_policies()


@pytest.fixture
def demo_db():
    return open_demo_db()


@pytest.fixture
def ctx(demo_db, pol):
    return ToolContext(demo_db, "CUS-001", pol)


@pytest.fixture
def agent():
    return Agent(RuleBackend())


@pytest.fixture
def session(agent, demo_db):
    return agent.start_session(demo_db, "CUS-001")
