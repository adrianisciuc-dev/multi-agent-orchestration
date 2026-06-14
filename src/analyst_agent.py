"""
Analyst Agent - TODO: Implementează nodurile
"""
import json
import logging
import re
from pathlib import Path

import pandas as pd
from langgraph.graph import StateGraph, END
from skillab import get_llm
from skillab.llm.base import LLMProvider
from skillab.prompts import PromptRegistry
from skillab.tools import ToolWrapper

from state import AnalystState, QueryStep, ToolStep, StepResult
from nl2sql_agent import NL2SQLAgent

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


class AnalystAgent:
    """
    Flow:
        make_plan → execute_step (loop) → synthesize

    Plan steps:
        - QueryStep: query pe tabel via NL2SQL
        - ToolStep: apel tool din registry (join_data, filter_data)

    Rezultatele sunt stocate în state.slices[step.id] = DataFrame
    """

    def __init__(
        self,
        tables_config: dict[str, dict],
        db_url: str = "postgresql://demo:demo123@localhost:5433/rag_demo",
        llm: LLMProvider | None = None,
    ):
        self.db_url = db_url
        self.llm = llm or get_llm()
        self.prompts = PromptRegistry(str(PROMPTS_DIR))

        # Load table info + create NL2SQL agents
        self.tables_info = []
        self.sql_agents: dict[str, NL2SQLAgent] = {}

        for table_name, config in tables_config.items():
            schema = json.loads(Path(config["schema_path"]).read_text())
            self.tables_info.append({
                "name": table_name,
                "description": schema.get("description", ""),
                "columns": list(schema.get("columns", {}).keys()),
            })
            self.sql_agents[table_name] = NL2SQLAgent(
                table_name=table_name,
                schema_path=config["schema_path"],
                db_url=db_url,
                llm=self.llm,
            )

        # Tool catalog pentru prompt
        self.tools_catalog = ToolWrapper.to_prompt_string()

        self.graph = self._build_graph()

    # === NODES ===

    def node_make_plan(self, state: AnalystState) -> dict:
        """Creează planul de execuție: QueryStep-uri și ToolStep-uri."""
        logger.info(f"[PLAN] {state.question}")

        prompt = self.prompts.render(
            "analyst_plan",
            tables=self.tables_info,
            tools_catalog=self.tools_catalog,
            question=state.question,
            history=[],
        )
        response = self.llm.generate_sync([{"role": "user", "content": prompt}])

        # Try ```json block, then bare {...} object
        match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            obj_match = re.search(r"\{.*\}", response, re.DOTALL)
            json_str = obj_match.group(0) if obj_match else ""

        if not json_str.strip():
            # LLM didn't return JSON - build a single-step plan from the question
            logger.warning("[PLAN] LLM returned no JSON, building default single-step plan")
            data = {
                "reasoning": "Plan simplu: o singură interogare",
                "steps": [{
                    "id": "q1",
                    "action": "query",
                    "table": self.tables_info[0]["name"] if self.tables_info else "",
                    "sub_question": state.question,
                }],
            }
        else:
            data = json.loads(json_str)

        reasoning = data.get("reasoning", "")
        plan: list[QueryStep | ToolStep] = []
        for step in data.get("steps", []):
            if step.get("action") == "query":
                plan.append(QueryStep(**step))
            elif step.get("action") == "tool":
                plan.append(ToolStep(**step))

        if not plan:
            return {
                "reasoning": reasoning,
                "plan": [],
                "current_step": 0,
                "slices": {},
                "step_results": [],
                "status": "no_plan",
            }

        return {"reasoning": reasoning, "plan": plan, "current_step": 0, "slices": {}, "step_results": []}

    def node_execute_step(self, state: AnalystState) -> dict:
        """Execută pasul curent din plan și stochează rezultatul în slices."""
        step_idx = state.current_step
        step = state.plan[step_idx]
        logger.info(f"[EXECUTE] step {step.id}: {step.action}")

        if step.action == "query":
            result, df = self._execute_query(step)
        elif step.action == "tool":
            result, df = self._execute_tool(step, state.slices)
        else:
            result = StepResult(
                step_id=step.id,
                action=step.action,
                description=f"Unknown action: {step.action}",
                status="failed",
                error=f"Action '{step.action}' not supported",
            )
            df = None

        # Update slices dacă execuția a reușit
        new_slices = dict(state.slices)
        if df is not None:
            new_slices[step.id] = df

        return {
            "slices": new_slices,
            "step_results": state.step_results + [result],
            "current_step": step_idx + 1,
        }

    def _execute_query(self, step: QueryStep) -> tuple[StepResult, pd.DataFrame | None]:
        """Execută query pe tabel via NL2SQL agent."""
        agent = self.sql_agents.get(step.table)
        if not agent:
            return StepResult(
                step_id=step.id,
                action=step.action,
                description=step.sub_question,
                status="failed",
                error=f"No agent for table '{step.table}'",
            ), None

        try:
            raw = agent.run(step.sub_question)
        except Exception as e:
            logger.exception(f"NL2SQL failed for step {step.id}")
            return StepResult(
                step_id=step.id,
                action=step.action,
                description=step.sub_question,
                status="failed",
                error=str(e),
            ), None

        # LangGraph .invoke() returns dict
        if isinstance(raw, dict):
            nl2sql_status = raw.get("status", "failed")
            nl2sql_result_df = raw.get("result")
            nl2sql_error = raw.get("execution_error") or raw.get("validation_error") or ""
        else:
            nl2sql_status = raw.status
            nl2sql_result_df = raw.result
            nl2sql_error = raw.execution_error or raw.validation_error or ""

        if nl2sql_status != "success":
            return StepResult(
                step_id=step.id,
                action=step.action,
                description=step.sub_question,
                status="failed",
                error=nl2sql_error,
            ), None

        return StepResult(
            step_id=step.id,
            action=step.action,
            description=step.sub_question,
            status="success",
            row_count=len(nl2sql_result_df) if nl2sql_result_df is not None else 0,
        ), nl2sql_result_df

    def _execute_tool(
        self,
        step: ToolStep,
        slices: dict[str, pd.DataFrame],
    ) -> tuple[StepResult, pd.DataFrame | None]:
        """Execută un tool din registry folosind slices."""
        # Validare input_steps - verifică că ID-urile există în slices
        for input_id in step.input_steps:
            if input_id not in slices:
                return StepResult(
                    step_id=step.id,
                    action=step.action,
                    description=f"{step.tool_name}",
                    status="failed",
                    error=f"Input step '{input_id}' not found in slices",
                ), None

        # Construiește argumentele pentru tool (convenție: input_dfs + params)
        input_dfs = [slices[input_id] for input_id in step.input_steps]
        args = {"input_dfs": input_dfs, **step.params}

        # Execută tool
        try:
            result_df = ToolWrapper.call(step.tool_name, args)
        except NotImplementedError as e:
            return StepResult(
                step_id=step.id,
                action=step.action,
                description=f"{step.tool_name}",
                status="failed",
                error=f"Tool not implemented: {e}",
            ), None
        except Exception as e:
            logger.exception(f"Tool {step.tool_name} failed")
            return StepResult(
                step_id=step.id,
                action=step.action,
                description=f"{step.tool_name}",
                status="failed",
                error=str(e),
            ), None

        return StepResult(
            step_id=step.id,
            action=step.action,
            description=f"{step.tool_name}({step.params})",
            status="success",
            row_count=len(result_df),
        ), result_df

    def node_synthesize(self, state: AnalystState) -> dict:
        """Sintetizează răspunsul final din rezultatele execuției."""
        logger.info("[SYNTHESIZE]")

        final_data = None
        if state.plan:
            last_id = state.plan[-1].id
            if last_id in state.slices:
                final_data = state.slices[last_id].head(10).to_string(index=False)

        prompt = self.prompts.render(
            "analyst_synthesize",
            question=state.question,
            reasoning=state.reasoning,
            results=state.step_results,
            final_data=final_data,
        )
        answer = self.llm.generate_sync([{"role": "user", "content": prompt}])

        has_success = any(r.status == "success" for r in state.step_results)
        status = "success" if has_success else "failed"

        return {"answer": answer, "status": status}

    # === ROUTING ===

    def _route_after_plan(self, state: AnalystState) -> str:
        return "execute_step" if state.plan else "synthesize"

    def _route_after_execute(self, state: AnalystState) -> str:
        return "execute_step" if state.current_step < len(state.plan) else "synthesize"

    # === GRAPH ===

    def _build_graph(self):
        graph = StateGraph(AnalystState)

        graph.add_node("make_plan", self.node_make_plan)
        graph.add_node("execute_step", self.node_execute_step)
        graph.add_node("synthesize", self.node_synthesize)

        graph.set_entry_point("make_plan")
        graph.add_conditional_edges("make_plan", self._route_after_plan, ["execute_step", "synthesize"])
        graph.add_conditional_edges("execute_step", self._route_after_execute, ["execute_step", "synthesize"])
        graph.add_edge("synthesize", END)

        return graph.compile()

    def chat(self, question: str) -> AnalystState:
        """Execută agentul."""
        initial = AnalystState(question=question)
        return self.graph.invoke(initial)
