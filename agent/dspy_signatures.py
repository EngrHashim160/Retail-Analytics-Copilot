from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import dspy


class RouteSignature(dspy.Signature):
    """Choose between rag, sql, or hybrid."""

    question = dspy.InputField()
    route = dspy.OutputField(desc="one of rag, sql, hybrid")


class PlanSignature(dspy.Signature):
    """Extract constraints needed for SQL or synthesis."""

    question = dspy.InputField()
    retrieved = dspy.InputField(desc="retrieved doc snippets with ids")
    plan = dspy.OutputField(
        desc="constraints such as date ranges, categories, kpis, entities"
    )


class NLToSQLSignature(dspy.Signature):
    """Map natural language question to SQLite SQL."""

    question = dspy.InputField()
    plan = dspy.InputField()
    schema = dspy.InputField(desc="table -> columns mapping")
    sql = dspy.OutputField(desc="SQLite query")


class SynthesisSignature(dspy.Signature):
    """Turn intermediate signals into the final answer."""

    question = dspy.InputField()
    format_hint = dspy.InputField()
    plan = dspy.InputField()
    retrieved = dspy.InputField()
    sql_rows = dspy.InputField()
    sql_columns = dspy.InputField()
    citations = dspy.InputField()
    answer = dspy.OutputField(desc="typed answer matching format_hint")
    confidence = dspy.OutputField(desc="0-1 score")
    explanation = dspy.OutputField(desc="short rationale within 2 sentences")


def configure_dspy(model: Optional[str] = None, temperature: float = 0.2) -> None:
    target_model = model or os.getenv(
        "DSPY_MODEL", "ollama:phi3.5:3.8b-mini-instruct-q4_K_M"
    )
    lm = dspy.Ollama(model=target_model, max_tokens=512, temperature=temperature)
    dspy.settings.configure(lm=lm)


class RouterModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.program = dspy.ChainOfThought(RouteSignature)

    def forward(self, question: str) -> str:
        result = self.program(question=question)
        route = (result.route or "hybrid").strip().lower()
        if route not in {"rag", "sql", "hybrid"}:
            return "hybrid"
        return route


class PlannerModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.program = dspy.ChainOfThought(PlanSignature)

    def forward(self, question: str, retrieved: List[Dict]) -> str:
        snippets = [
            f"{item['chunk_id']}: {item['content']}" for item in retrieved
        ]
        text = "\n".join(snippets)
        return self.program(question=question, retrieved=text).plan


class NLToSQLModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.program = dspy.ChainOfThought(NLToSQLSignature)

    def forward(self, question: str, plan: str, schema: Dict[str, List[str]]) -> str:
        return self.program(question=question, plan=plan, schema=schema).sql


class SynthesizerModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.program = dspy.ChainOfThought(SynthesisSignature)

    def forward(
        self,
        question: str,
        format_hint: str,
        plan: str,
        retrieved: List[Dict],
        sql_rows: List,
        sql_columns: List[str],
        citations: List[str],
    ) -> dspy.Prediction:
        snippets = [
            f"{item['chunk_id']} ({round(item.get('score', 0),3)}): {item['content']}"
            for item in retrieved
        ]
        joined = "\n".join(snippets)
        return self.program(
            question=question,
            format_hint=format_hint,
            plan=plan,
            retrieved=joined,
            sql_rows=sql_rows,
            sql_columns=sql_columns,
            citations=citations,
        )


@dataclass
class OptimizationResult:
    before: float
    after: float
    module: dspy.Module


def optimize_router(train_examples: List[Dict]) -> OptimizationResult:
    if not train_examples:
        module = RouterModule()
        return OptimizationResult(before=0.0, after=0.0, module=module)

    def evaluate(mod: RouterModule) -> float:
        correct = 0
        for item in train_examples:
            pred = mod(question=item["question"])
            if pred == item["route"]:
                correct += 1
        return correct / len(train_examples)

    base_module = RouterModule()
    before = evaluate(base_module)

    teleprompter = dspy.BootstrapFewShotWithRandomSearch(
        metric=lambda gold, pred, trace=None: int(pred.route.strip().lower() == gold),
        num_candidates=4,
        max_iters=2,
    )
    trainset = [
        (
            {"question": ex["question"]},
            ex["route"],
        )
        for ex in train_examples
    ]
    optimized_program = teleprompter.compile(RouteSignature, trainset=trainset)
    tuned_module = RouterModule()
    tuned_module.program = optimized_program
    after = evaluate(tuned_module)
    return OptimizationResult(before=before, after=after, module=tuned_module)
