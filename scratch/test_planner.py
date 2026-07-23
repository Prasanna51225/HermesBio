"""
Smoke test for agents/base.py and agents/planner.py
Run from project root: .\venv\Scripts\python.exe scratch\test_planner.py
"""
import sys, os, json
sys.path.insert(0, os.path.abspath("."))

from agents.base import extract_json
from agents.planner import PlannerAgent, ResearchPlan, TaskType
from models.schemas import ResearchQuestion

# --- extract_json tests ---
assert extract_json('{"a": 1}') == {"a": 1}, "direct JSON failed"
fence = '```json\n{"a": 2}\n```'
assert extract_json(fence) == {"a": 2}, "fenced JSON failed"
embedded = 'Here is the result: {"tasks": []}'
assert extract_json(embedded) == {"tasks": []}, "embedded JSON failed"
print("extract_json: all 3 format cases pass")

# --- Fallback plan test (no LLM call) ---
rq = ResearchQuestion(
    question="What deep learning methods best detect atrial fibrillation from ECG signals?",
    domain="cardiology",
    keywords=["atrial fibrillation", "deep learning", "ECG"],
    max_papers=20,
)
agent = PlannerAgent()
plan  = agent._fallback_plan(rq)

assert isinstance(plan, ResearchPlan)
assert len(plan.tasks) == 5
types_present = {t.task_type for t in plan.tasks}
assert types_present == set(TaskType), f"Missing types: {set(TaskType) - types_present}"
print(f"Fallback plan: {len(plan.tasks)} tasks, all 5 task types present")
for t in plan.tasks:
    print(f"  [{t.priority}] {t.task_type.value:25s} -> {t.target_agent:20s}: {t.title[:50]}")

# Verify depends_on chain
synth = next(t for t in plan.tasks if t.task_type == TaskType.SYNTHESISE)
exp   = next(t for t in plan.tasks if t.task_type == TaskType.DESIGN_EXPERIMENT)
assert TaskType.SEARCH_LITERATURE in synth.depends_on
assert TaskType.SYNTHESISE         in exp.depends_on
print("Dependency chain verified: SYNTHESISE depends on retrieval tasks; DESIGN_EXPERIMENT depends on SYNTHESISE")

# JSON roundtrip
dumped  = plan.model_dump_json()
reloaded = ResearchPlan.model_validate_json(dumped)
assert reloaded.research_question_id == plan.research_question_id
print("JSON roundtrip: OK")

print("\nAll Planner smoke tests PASSED")
