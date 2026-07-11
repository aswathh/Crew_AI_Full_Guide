# CrewAI Complete Guide: Basics to Advanced

A hands-on, interactive reference for learning CrewAI from the ground up. Every concept is paired with runnable syntax and a plain-language explanation, so you can read top to bottom or jump straight to the section you need.

CrewAI is a standalone Python framework (no LangChain dependency) for building multi-agent AI systems. It gives you two complementary building blocks:

- Crews: autonomous teams of role-based agents that collaborate to finish tasks
- Flows: event-driven, deterministic workflows that give you precise control over execution order, state, and branching

This guide covers both, starting from zero.

---

## Table of Contents

1. [Why CrewAI](#1-why-crewai)
2. [Installation and Project Setup](#2-installation-and-project-setup)
3. [Core Concept: Agent](#3-core-concept-agent)
4. [Core Concept: Task](#4-core-concept-task)
5. [Core Concept: Crew](#5-core-concept-crew)
6. [Process Types: Sequential vs Hierarchical](#6-process-types-sequential-vs-hierarchical)
7. [Tools: Built-in and Custom](#7-tools-built-in-and-custom)
8. [Structured Output with Pydantic](#8-structured-output-with-pydantic)
9. [Memory](#9-memory)
10. [Knowledge Sources](#10-knowledge-sources)
11. [YAML-Based Configuration (Production Pattern)](#11-yaml-based-configuration-production-pattern)
12. [LLM Configuration (OpenAI, Claude, Groq, Ollama)](#12-llm-configuration-openai-claude-groq-ollama)
13. [Callbacks, Guardrails, and Human Input](#13-callbacks-guardrails-and-human-input)
14. [CrewAI Flows: Event-Driven Orchestration](#14-crewai-flows-event-driven-orchestration)
15. [Combining Crews and Flows](#15-combining-crews-and-flows)
16. [Async Execution](#16-async-execution)
17. [Debugging and Cost Control](#17-debugging-and-cost-control)
18. [Full Project Walkthrough: Research and Report Crew](#18-full-project-walkthrough-research-and-report-crew)
19. [Production Best Practices](#19-production-best-practices)
20. [Further Resources](#20-further-resources)

---

## 1. Why CrewAI

Think of CrewAI as a way to build a virtual company instead of writing one giant prompt. You hire "employees" (agents), give each one a job description (role, goal, backstory), hand them a task with a clear deliverable, and put them in a crew that runs the work in a defined order.

Compared to graph-based frameworks like LangGraph, CrewAI trades some low-level control for speed of development. You do not need to model state machines or directed graphs to get a working multi-agent system. For workflows that map naturally to a small team of roles (research, write, review, for example), CrewAI gets you to a working prototype the fastest.

Two mental models to keep side by side:

| Concept | Best for | Control style |
|---|---|---|
| Crew | Autonomous collaboration, delegation, open-ended reasoning | Agents decide amongst themselves |
| Flow | Deterministic pipelines, branching, state, production reliability | You decide the exact path |

Most production systems end up using both: a Flow as the outer skeleton, with one or more Crews plugged in as steps.

---

## 2. Installation and Project Setup

CrewAI requires Python 3.10 or higher (below 3.14) and uses `uv` for dependency management.

```bash
pip install uv
uv pip install crewai
uv pip install 'crewai[tools]'
```

Scaffold a new project using the CLI, which generates a ready-to-run folder structure:

```bash
crewai create crew my_first_crew
cd my_first_crew
```

This generates:

```
my_first_crew/
  src/
    my_first_crew/
      config/
        agents.yaml
        tasks.yaml
      crew.py
      main.py
  .env
  pyproject.toml
```

Set your LLM API key in `.env`:

```
OPENAI_API_KEY=your_key_here
```

Run the crew:

```bash
crewai run
```

Explanation: the CLI is not mandatory, you can write everything by hand in a single `.py` file too (shown below), but the generated structure is the pattern CrewAI expects once a project grows past a toy example.

---

## 3. Core Concept: Agent

An Agent is a worker with a role, a goal, and a backstory. The backstory is not decoration; it is prompt content that shapes how the agent reasons and what it prioritizes.

```python
from crewai import Agent

researcher = Agent(
    role="Senior Research Analyst",
    goal="Find accurate, up-to-date information on {topic}",
    backstory=(
        "You work at a tech think tank. You are known for your ability "
        "to find the signal in noisy data and always cite your sources."
    ),
    verbose=True,
    allow_delegation=False,
)
```

Key parameters explained:

- `role`: a short label the agent identifies with; also injected into its system prompt
- `goal`: the outcome the agent is optimizing for on every task it touches
- `backstory`: context that biases tone, priorities, and depth of reasoning
- `verbose`: prints the agent's reasoning steps to your terminal, essential while learning
- `allow_delegation`: if `True`, this agent can hand off sub-tasks to other agents in the crew
- `tools`: a list of tools the agent is allowed to call (covered in section 7)
- `llm`: which model powers this specific agent (covered in section 12)
- `max_iter`: maximum reasoning loops before the agent is forced to give its best answer (default 25, usually should be lowered)

Interactive tip: start with `allow_delegation=False` on every agent until you understand what each one produces alone. Delegation multiplies token usage and debugging difficulty.

---

## 4. Core Concept: Task

A Task is a unit of work assigned to an agent. It has two required fields that matter more than anything else in the whole framework: `description` and `expected_output`.

```python
from crewai import Task

research_task = Task(
    description=(
        "Research the current state of {topic}. Identify 3 major trends, "
        "2 credible sources for each, and any conflicting data points."
    ),
    expected_output=(
        "A structured bullet list with exactly 3 trends, each followed by "
        "supporting sources and a one-line note on any disagreement in the data."
    ),
    agent=researcher,
)
```

Explanation: `expected_output` is not documentation, it is the deliverable spec the agent is graded against internally. Vague `expected_output` is the single most common cause of vague results in CrewAI. Be as specific here as you would be briefing a new hire.

Tasks can also depend on each other:

```python
writing_task = Task(
    description="Write a 500-word summary based on the research findings.",
    expected_output="A polished 500-word article in markdown, with a headline.",
    agent=writer,
    context=[research_task],
)
```

`context=[research_task]` means the output of `research_task` is automatically passed into this task's prompt. This is how you chain work between agents without manually wiring strings together.

Other useful Task parameters:

- `output_pydantic`: force the output into a Pydantic schema (see section 8)
- `output_file`: write the raw output to disk automatically
- `async_execution`: run this task in parallel with others (see section 16)
- `human_input`: pause and ask a human to approve/edit the output before continuing

---

## 5. Core Concept: Crew

A Crew wires agents and tasks together and decides how they run.

```python
from crewai import Crew, Process

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=True,
)

result = crew.kickoff(inputs={"topic": "small language models"})
print(result.raw)
```

Explanation:

- `agents` and `tasks` are just the lists you already built
- `process` decides execution order (section 6)
- `kickoff(inputs=...)` starts the run; any `{placeholder}` in a role, goal, backstory, or description gets filled from `inputs`
- the returned `CrewOutput` object has `.raw` (plain text), `.pydantic` (if you set `output_pydantic`), `.tasks_output` (per-task results), and `.token_usage`

Interactive exercise: change `research_task`'s `expected_output` to be vague ("write something about the topic") versus specific, run both, and compare `result.raw`. This single change teaches you more about CrewAI than any amount of reading.

---

## 6. Process Types: Sequential vs Hierarchical

```python
from crewai import Process

# Tasks run strictly in the order given
crew = Crew(agents=[...], tasks=[...], process=Process.sequential)

# A manager agent is auto-created (or provided) to delegate work dynamically
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.hierarchical,
    manager_llm="gpt-4o",
)
```

Sequential: tasks execute one after another in the exact order you listed them. Fully deterministic, easiest to debug, and the recommended default.

Hierarchical: CrewAI inserts a manager agent (or uses one you supply via `manager_agent=`) that looks at the task list and decides which agent handles what, and in what order, at runtime. This is more flexible but less predictable, since the manager's delegation decisions are themselves LLM calls that can vary run to run.

Practical guidance: prefer sequential in production unless you have a genuine need for dynamic task allocation. Hierarchical adds a layer of non-determinism that makes failures harder to reproduce and debug.

---

## 7. Tools: Built-in and Custom

Tools give agents the ability to act on the world: search the internet, read a file, query an API, run code.

Using a built-in tool:

```python
from crewai_tools import SerperDevTool

search_tool = SerperDevTool()

researcher = Agent(
    role="Senior Research Analyst",
    goal="Find accurate information on {topic}",
    backstory="...",
    tools=[search_tool],
)
```

Writing a custom tool:

```python
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

class WeatherInput(BaseModel):
    city: str = Field(..., description="City name to check weather for")

class WeatherTool(BaseTool):
    name: str = "Weather Checker"
    description: str = "Returns the current weather for a given city"
    args_schema: type[BaseModel] = WeatherInput

    def _run(self, city: str) -> str:
        # replace with a real API call
        return f"It is sunny in {city}."

weather_tool = WeatherTool()
```

Explanation: `name` and `description` are not just labels, they are what the agent reads to decide whether this tool is relevant to the current step. A vague description leads to the agent either never using the tool or misusing it. The `args_schema` enforces that the agent calls the tool with the correct argument shape.

Design guidance drawn from real deployments: give each agent 1 to 3 focused tools with a narrow purpose rather than 6+ generic ones. Broad tool sets combined with a broad goal are the most common cause of agents looping or picking the wrong tool.

---

## 8. Structured Output with Pydantic

By default a task's output is free text. For anything you plan to parse programmatically, force a schema instead.

```python
from pydantic import BaseModel
from typing import List

class ResearchFindings(BaseModel):
    trends: List[str]
    sources: List[str]
    conflicting_data: str

research_task = Task(
    description="Research {topic} and list 3 trends with sources.",
    expected_output="A structured object with trends, sources, and conflicting_data.",
    agent=researcher,
    output_pydantic=ResearchFindings,
)

result = crew.kickoff(inputs={"topic": "edge AI"})
findings: ResearchFindings = result.pydantic
print(findings.trends)
```

Explanation: CrewAI validates the LLM's output against your schema and retries if it does not conform. This removes brittle string parsing from your pipeline and is one of the highest-leverage reliability improvements you can make, especially once a task's output feeds into another system or task.

---

## 9. Memory

Memory lets a crew retain information across task executions within a run, and optionally across separate runs.

```python
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    memory=True,
)
```

Memory types under the hood:

- Short-term memory: context relevant to the current execution, cleared after the run
- Long-term memory: persisted across runs, backed by local storage, so the crew can recall past outcomes
- Entity memory: tracks specific people, places, or things mentioned across tasks so agents stay consistent

Explanation: turn memory on once you notice a crew "forgetting" details a later task needs, or once you want a crew to improve across repeated runs on similar inputs. For a first learning project, leave `memory=False` (the default) until you have a concrete reason to need it, since it adds moving parts to debug.

---

## 10. Knowledge Sources

Knowledge lets you ground agents in your own documents rather than only their training data or live tool calls.

```python
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource

company_policy = StringKnowledgeSource(
    content="Our return policy allows returns within 30 days with a receipt."
)

support_agent = Agent(
    role="Customer Support Specialist",
    goal="Answer customer questions using company policy",
    backstory="...",
    knowledge_sources=[company_policy],
)
```

CrewAI also supports file-based and URL-based knowledge sources (PDF, CSV, JSON, web pages) using the same pattern. Explanation: knowledge sources are injected as retrievable context, similar in spirit to a lightweight RAG layer built directly into the agent, without you having to stand up a separate vector database for small, static reference material.

---

## 11. YAML-Based Configuration (Production Pattern)

Hardcoding agents and tasks in Python works for learning, but the recommended production pattern separates configuration from code.

`config/agents.yaml`:

```yaml
researcher:
  role: >
    Senior Research Analyst
  goal: >
    Find accurate, up-to-date information on {topic}
  backstory: >
    You work at a tech think tank and are known for finding signal in noise.

writer:
  role: >
    Technical Content Writer
  goal: >
    Turn research into a clear, engaging article
  backstory: >
    You have written for major technical publications for a decade.
```

`config/tasks.yaml`:

```yaml
research_task:
  description: >
    Research the current state of {topic}. Identify 3 major trends.
  expected_output: >
    A structured bullet list with exactly 3 trends and sources.
  agent: researcher

writing_task:
  description: >
    Write a 500-word summary based on the research findings.
  expected_output: >
    A polished 500-word article in markdown with a headline.
  agent: writer
  context:
    - research_task
```

`crew.py`:

```python
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, task, crew

@CrewBase
class ResearchCrew:
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def researcher(self) -> Agent:
        return Agent(config=self.agents_config["researcher"], verbose=True)

    @agent
    def writer(self) -> Agent:
        return Agent(config=self.agents_config["writer"], verbose=True)

    @task
    def research_task(self) -> Task:
        return Task(config=self.tasks_config["research_task"])

    @task
    def writing_task(self) -> Task:
        return Task(config=self.tasks_config["writing_task"])

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
```

Explanation: this is exactly what `crewai create crew` scaffolds for you. The YAML files hold everything that a non-engineer (or a future version of you) might want to tweak, decoupling prompt content from orchestration logic. This is the pattern used in real projects, not just tutorials.

---

## 12. LLM Configuration (OpenAI, Claude, Groq, Ollama)

CrewAI uses LiteLLM under the hood, so any LiteLLM-supported provider works by changing a model string.

```python
from crewai import LLM

# Anthropic Claude
claude_llm = LLM(model="anthropic/claude-sonnet-4-5", temperature=0.3)

# Groq (fast, generous free tier)
groq_llm = LLM(model="groq/llama-3.3-70b-versatile", temperature=0.3)

# Local model via Ollama
local_llm = LLM(model="ollama/llama3.1")

researcher = Agent(
    role="Senior Research Analyst",
    goal="...",
    backstory="...",
    llm=groq_llm,
)
```

Set the matching environment variable in `.env` (`ANTHROPIC_API_KEY`, `GROQ_API_KEY`, and so on). You can mix providers within the same crew, for example a strong model for the writer and a cheaper or local model for a simple summarizer agent. This per-role model assignment is usually the single biggest lever for controlling cost without sacrificing output quality where it matters.

---

## 13. Callbacks, Guardrails, and Human Input

Callbacks let you hook into a task's completion, useful for logging, custom validation, or triggering side effects.

```python
def log_task_output(output):
    print(f"Task finished. Output length: {len(output.raw)}")

research_task = Task(
    description="...",
    expected_output="...",
    agent=researcher,
    callback=log_task_output,
)
```

Guardrails validate or transform output before it moves to the next task, and can force a retry:

```python
def must_have_three_trends(output):
    if output.raw.count("-") < 3:
        return (False, "Output must contain at least 3 bullet points.")
    return (True, output.raw)

research_task = Task(
    description="...",
    expected_output="...",
    agent=researcher,
    guardrail=must_have_three_trends,
)
```

Human-in-the-loop pauses execution for manual review:

```python
writing_task = Task(
    description="...",
    expected_output="...",
    agent=writer,
    human_input=True,
)
```

Explanation: guardrails are your first line of defense against hallucinated or malformed output reaching downstream systems. The recommended rollout pattern for any new production crew is to start with `human_input=True` on the highest-risk tasks, then gradually remove it as you gain confidence in the crew's reliability, rather than deploying fully autonomous from day one.

---

## 14. CrewAI Flows: Event-Driven Orchestration

A Crew is stateless between runs and has no built-in branching logic. Flows solve both problems. A Flow is a Python class where methods are decorated to define execution order, and state is a typed object that persists across steps.

```python
from crewai.flow.flow import Flow, start, listen, router
from pydantic import BaseModel

class PipelineState(BaseModel):
    topic: str = ""
    research_summary: str = ""
    lead_score: int = 0

class ResearchFlow(Flow[PipelineState]):

    @start()
    def get_topic(self):
        self.state.topic = "quantum-resistant encryption"

    @listen(get_topic)
    def run_research(self):
        result = research_crew.kickoff(inputs={"topic": self.state.topic})
        self.state.research_summary = result.raw

    @router(run_research)
    def decide_next_step(self):
        if len(self.state.research_summary) > 500:
            return "detailed_path"
        return "short_path"

    @listen("detailed_path")
    def deep_write(self):
        return writing_crew.kickoff(inputs={"summary": self.state.research_summary})

    @listen("short_path")
    def quick_write(self):
        return "Not enough research depth, skipping full article."

flow = ResearchFlow()
result = flow.kickoff()
```

Explanation of the decorators:

- `@start()`: marks the entry point of the flow
- `@listen(method_or_event)`: runs once the referenced step completes; this is how you chain steps
- `@router(method)`: inspects state and returns a string label, which routes execution to whichever `@listen("label")` matches, giving you conditional branching
- `self.state`: a typed Pydantic model shared across every step, automatically persisted so long-running flows can resume after a crash

Flows are the correct tool whenever you need: retries and error recovery at the orchestration level, conditional branching between different crews, or state that must survive across many sequential steps.

---

## 15. Combining Crews and Flows

The typical production shape is a Flow as the outer skeleton with one or more Crews plugged in as individual steps, exactly as shown in section 14 (`research_crew.kickoff(...)` called from inside a Flow method). This gives you:

- deterministic control at the pipeline level, from Flows
- autonomous reasoning within a given step, from Crews

A simple mental rule: if you are asking "what order should things happen in, and what do I do when something fails," reach for a Flow. If you are asking "how should this team figure out the best way to solve this specific sub-problem," reach for a Crew.

---

## 16. Async Execution

Independent tasks can run in parallel instead of waiting on each other.

```python
research_task_a = Task(
    description="Research competitor A",
    expected_output="...",
    agent=researcher,
    async_execution=True,
)

research_task_b = Task(
    description="Research competitor B",
    expected_output="...",
    agent=researcher,
    async_execution=True,
)

summary_task = Task(
    description="Summarize both competitor research findings",
    expected_output="...",
    agent=writer,
    context=[research_task_a, research_task_b],
)
```

Explanation: `async_execution=True` lets `research_task_a` and `research_task_b` run concurrently since neither depends on the other. `summary_task` still waits for both, since it lists them in `context`. Crews and Flows also support `kickoff_async` and native `async`/`await` if you are running everything inside an async application.

---

## 17. Debugging and Cost Control

Practical lessons that matter more than any single API detail:

- Set `verbose=True` on agents and the crew while learning, so you can see the full reasoning chain rather than only the final output
- `max_iter` defaults to 25 reasoning loops per agent; leave it that high during development only, and lower it to 5 to 8 in production, since a single stuck agent can otherwise burn far more tokens than the rest of the run combined
- Vague `expected_output` is the most common source of vague results; tighten it before you touch anything else
- Prefer `Process.sequential` unless you have a concrete need for `Process.hierarchical`; hierarchical delegation is itself an LLM decision and adds non-determinism that makes bugs harder to reproduce
- Use `output_pydantic` anywhere a task's output feeds into code, another task, or a UI
- Assign cheaper or local models to simple roles (a summarizer, a formatter) and reserve your strongest model for the role that actually needs the reasoning depth; this is normally the single biggest cost lever available
- Add guardrails and `human_input=True` on your riskiest tasks first, and remove them gradually as the crew proves reliable, rather than deploying fully autonomous from the start

---

## 18. Full Project Walkthrough: Research and Report Crew

A complete, runnable example bringing several concepts together in one file.

```python
import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool
from pydantic import BaseModel
from typing import List

os.environ["SERPER_API_KEY"] = "your_serper_key"
os.environ["GROQ_API_KEY"] = "your_groq_key"

llm = LLM(model="groq/llama-3.3-70b-versatile", temperature=0.4)
search_tool = SerperDevTool()

researcher = Agent(
    role="Senior Research Analyst",
    goal="Find accurate, current information on {topic}",
    backstory="You find signal in noisy data and always cite sources.",
    tools=[search_tool],
    llm=llm,
    verbose=True,
    max_iter=8,
)

writer = Agent(
    role="Technical Content Writer",
    goal="Turn research into a clear, engaging article",
    backstory="You have written for major technical publications for a decade.",
    llm=llm,
    verbose=True,
    max_iter=8,
)

class ResearchFindings(BaseModel):
    trends: List[str]
    sources: List[str]

research_task = Task(
    description="Research {topic}. Identify 3 major trends with sources.",
    expected_output="A structured object with trends and sources.",
    agent=researcher,
    output_pydantic=ResearchFindings,
)

writing_task = Task(
    description="Write a 400-word article based on the research findings.",
    expected_output="A polished 400-word markdown article with a headline.",
    agent=writer,
    context=[research_task],
    output_file="output/article.md",
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    result = crew.kickoff(inputs={"topic": "on-device small language models"})
    print(result.raw)
```

Run it:

```bash
python main.py
```

Explanation: this single file demonstrates a role-based two-agent crew, a real tool, structured output on the research step, context-based chaining into the writing step, an automatic file export, and a cost-conscious `max_iter` cap. This is a reasonable template to copy and adapt for your own first project.

---

## 19. Production Best Practices

- Start every new agent with a narrow role, 1 to 3 tools, and a specific backstory; broaden only once you see it working reliably on the simple version
- Keep `expected_output` as specific as a real work ticket; treat it as a contract, not a suggestion
- Default to `Process.sequential`; only move to `Process.hierarchical` once you have a concrete case for dynamic delegation
- Use `output_pydantic` for any output that another system will consume
- Set `max_iter` deliberately rather than relying on the default
- Add observability early (traces, token usage logging) rather than after something breaks in production
- Roll out with `human_input=True` on the riskiest steps first, and reduce human review gradually as trust in the crew's output grows
- Assign the cheapest model capable of doing each specific role's job; do not use your most expensive model everywhere by default

---

## 20. Further Resources

- Official documentation: https://docs.crewai.com
- Official GitHub repository: https://github.com/crewAIInc/crewai
- Community courses and certification: https://learn.crewai.com

---

This guide is meant to be read alongside a terminal. Clone it, run each snippet, and change one parameter at a time (an `expected_output`, a `process` type, a `max_iter` value) to see how the output changes. That loop of small experiments is the fastest way to build real intuition for CrewAI.
