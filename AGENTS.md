## Agents: Architecture, Roles, and Behaviors

This repository evaluates GPT-OSS on BrowseComp-Plus using its native browsing tools, and also includes the Toolathlon scaffold for running long-horizon, tool-using agents across diverse tasks.

- **BrowseComp-Plus path (this repo’s primary focus)**: A local search service + a browser tool + a GPT-OSS reasoning loop to produce high-quality research answers with sources.
- **Toolathlon scaffold**: A general-purpose agent runner that orchestrates tools (local + MCP servers), user simulators, model providers, logging, termination, and trajectory export/visualization.


### What this document covers
- What agents exist in this repo and how they’re wired
- Desired behaviors and policies for research agents and Toolathlon tasks
- Minimal setup and run commands
- Where to change models, tools, and termination logic


## Repository components that define “agents”

- BrowseComp-Plus agent (GPT-OSS-native):
  - `deploy_search_service.py`: local unified search API over BM25 or dense indexes (provides `/search` and `/get_content`).
  - `browser.py`: browser tool implementation for `search`, `open`, `find` backed by the local search API.
  - `deploy_agent.py`: orchestrates multi-worker runs over the dataset; streams assistant actions via vLLM and the Harmony protocol; loops until final answer.

- Toolathlon scaffold:
  - `Toolathlon/main.py`: entrypoint that loads configs and runs tasks via the scaffold.
  - `Toolathlon/utils/roles/task_agent.py`: core agent controller (creates agent, wires tools & MCP servers, runs interaction loop, tracks stats, handles context resets, saves logs).
  - `Toolathlon/utils/task_runner/runner.py`: builds a `TaskAgent` and runs a single task end-to-end with hooks and termination.
  - `Toolathlon/utils/api_model/model_provider.py`: model provider abstraction over many backends (OpenRouter, Anthropic, Google, local vLLM, “unified” OpenAI-compatible endpoints), with retry and light model-specific options.
  - `Toolathlon/utils/task_runner/termination_checkers.py`: simple, pluggable termination checks.
  - `vis_traj/server.py`: trajectory replay server.


## High-level flows

### A) BrowseComp-Plus research agent (GPT-OSS + native tools)

1) Start the local search service:

```bash
# BM25 example (see README for dense setup)
export LUCENE_EXTRA_DIR=/path/to/lucene-highlighter
export CORPUS_PARQUET_PATH="Tevatron/browsecomp-plus-corpus/data/*.parquet"
export LUCENE_INDEX_DIR="Tevatron/browsecomp-plus-indexes/main/bm25"
SEARCHER_TYPE="bm25" uvicorn deploy_search_service:app --host 0.0.0.0 --port 8000
```

2) Run the research agent:

```bash
python deploy_agent.py \
  --output_dir results/browsecomp_plus/gptoss_120b_high  \
  --model_name_or_path openai/gpt-oss-120b \
  --search_url "http://localhost:8000" \
  --data_path "Tevatron/browsecomp-plus/main/data/*.parquet" \
  --reasoning_effort high
```

3) Evaluate and visualize trajectories per the root `README.md`.

Key components in code:

```145:158:/Users/amirhossein/Repos/traj_visualize/deploy_search_service.py
@app.post("/search", response_model=Dict[str, List[SearchResponseItem]], tags=["search"])
def search(request: SearchRequest):
    hits = searcher.search(request.query, topn=request.topn)
    # ... assemble url/title/summary from corpus text ...
    return {"results": results}
```

```101:121:/Users/amirhossein/Repos/traj_visualize/browser.py
async def search(
    self, 
    query: str, 
    topn: int = 5,
    session = None,
):
    data = await self._post(
        session,
        "/search",
        {"query": query, "topn": topn},
    )
    # ... render a simple HTML results page for the model to browse ...
```

```117:146:/Users/amirhossein/Repos/traj_visualize/deploy_agent.py
messages = [
    Message.from_role_and_content(Role.SYSTEM, system_message_content),
    Message.from_role_and_content(Role.DEVELOPER, DEVELOPER_CONTENT),
    Message.from_role_and_content(Role.USER, "Question: " + question),
]
# loop: model emits tool calls to browser.search/open/find; stop when assistant channel == "final"
```


### B) Toolathlon scaffold agent

Run a single Toolathlon task (after following Toolathlon’s README for env/setup):

```bash
bash Toolathlon/scripts/run_single_containerized.sh finalpool/{taskname} normal {dump_path} {model-name}
```

Key components in code:

```49:66:/Users/amirhossein/Repos/traj_visualize/Toolathlon/utils/task_runner/runner.py
task_agent = TaskAgent(
    task_config=task_config,
    agent_config=agent_config,
    agent_model_provider=agent_model_provider,
    user_config=user_config,
    user_client=user_client,
    mcp_config=mcp_config,
    agent_hooks=agent_hooks,
    run_hooks=run_hooks,
    termination_checker=partial(default_termination_checker, ...),
    debug=debug,
    allow_resume=allow_resume,
    manual=manual,
    single_turn_mode=single_turn_mode,
)
```

```421:438:/Users/amirhossein/Repos/traj_visualize/Toolathlon/utils/roles/task_agent.py
self.agent = Agent(
    name="Assistant",
    instructions=self.task_config.system_prompts.agent,
    model=self.agent_model_provider.get_model(...),
    mcp_servers=[*self.mcp_manager.get_all_connected_servers()],
    tools=local_tools,
    hooks=self.agent_hooks,
    model_settings=ModelSettings(...),
)
```

```3:11:/Users/amirhossein/Repos/traj_visualize/Toolathlon/utils/task_runner/termination_checkers.py
def default_termination_checker(content: str, recent_tools: List[Dict], ...):
    if check_target == "user":
        for stop_phrase in user_stop_phrases:
            if stop_phrase in content:
                return True
    elif check_target == "agent":
        for tool in recent_tools:
            if tool['function']['name'] in agent_stop_tools:
                return True
    return False
```


## Desired agent behaviors

### Research (BrowseComp-Plus) agent
- Plan-search-read cycle:
  - Start with a brief plan. Ask: what sub-questions must be answered?
  - Use `browser.search` to cast a wide net; reformulate queries if results are weak.
  - Use `browser.open` and `browser.find` to read and locate evidence on-page.
- Evidence and sourcing:
  - Prefer authoritative sources; corroborate with ≥2 independent sources when feasible.
  - Quote minimally and summarize; include source URLs in the final answer.
  - If data conflicts, describe the disagreement and which source is more credible and why.
- Efficiency and control:
  - Avoid opening many low-quality pages; refine queries instead.
  - When stuck, summarize what’s known and explicitly try an alternative query angle.
  - Conclude decisively once sufficient evidence is gathered; don’t loop indefinitely.
- Output quality:
  - Provide a concise, direct answer first; follow with key reasoning and citations.
  - Use plain language; avoid speculative claims without support.

### Toolathlon tasks
- Safety and determinism:
  - Dry-run risky operations; confirm destructive actions (delete, overwrite, payment, etc.).
  - Prefer idempotent tool calls; verify postconditions; handle tool errors gracefully.
- Planning and state:
  - Outline a short plan before tool usage; revise plan as new info arrives.
  - Persist outputs to the task workspace when asked; use history tools to recall prior steps.
  - Handle context growth: summarize or rely on history tools; expect possible context resets.
- Termination:
  - Stop when task goals are met or when a stop-phrase/tool indicates completion (`claim_done` in local tools).
  - If blocked by missing credentials or permissions, clearly report what is needed to proceed.
- Communication:
  - Keep responses terse and high-signal; annotate critical decisions and assumptions.
  - For multi-step procedures, number the steps and mark progress.


## Configuration and models

- BrowseComp-Plus search service:
  - Required env:
    - `SEARCHER_TYPE`: `bm25` or `dense`
    - `CORPUS_PARQUET_PATH`: parquet glob for the corpus
    - For BM25: `LUCENE_INDEX_DIR`
    - For dense: `DENSE_INDEX_PATH`, `DENSE_MODEL_NAME`, optional `GPU_IDS`

- Toolathlon unified provider (OpenAI-compatible endpoints):
  - `TOOLATHLON_OPENAI_BASE_URL` and `TOOLATHLON_OPENAI_API_KEY` must be set to use the “unified” provider.
  - Alternatively select specific providers (Anthropic, Google, OpenRouter, local vLLM) in configs.

Model-specific notes (Toolathlon provider abstraction):

```860:888:/Users/amirhossein/Repos/traj_visualize/Toolathlon/utils/api_model/model_provider.py
'gpt-5-high': Dict(
    api_model={"openrouter": "openai/gpt-5"},
    price=[1.25/1000, 10/1000.0],
    concurrency=32,
    context_window=400000,
    openrouter_config={"provider": {"only": ["openai/default"]}}
)
```


## Extending tools

- Browse agent: implement new `browser.*` methods or new backends if you want to source from different indices/APIs.
- Toolathlon:
  - Add local tools by including functions in `utils/aux_tools/*` and registering in `local_tool_mappings`.
  - Add or enable MCP servers via `Toolathlon/configs/mcp_servers/*.yaml` and include them in task configs.
  - Modify termination logic in `utils/task_runner/termination_checkers.py` or per-task stop phrases.


## Logging and trajectory visualization

- Browse agent executions write per-question JSONL logs under `results/browsecomp_plus/...`.
- Toolathlon tasks save a `traj_log.json` plus conversation histories under each task’s workspace.
- Visualize any trajectory directory with:

```bash
uv run Toolathlon/vis_traj/server.py --port 8000 --res_path {dump_path}/finalpool/
```


## Quick “where-to-edit” map
- Research agent behavior and tool wiring: `deploy_agent.py`, `browser.py`
- Search service, retrieval strategy, and highlighting: `deploy_search_service.py`, `backend.py`
- Toolathlon agent orchestration: `Toolathlon/utils/roles/task_agent.py`, `Toolathlon/utils/task_runner/runner.py`
- Model selection/backends: `Toolathlon/utils/api_model/model_provider.py` (providers and mappings)
- Termination: `Toolathlon/utils/task_runner/termination_checkers.py` and per-task stop phrases


## Purpose recap

The primary goal here is to fairly evaluate GPT-OSS on BrowseComp-Plus using the tools it was trained with (search + browsing). The Toolathlon scaffold bundled in this repo provides a robust, general evaluation harness for long-horizon tool use and complements the research agent by enabling broader, realistic, and reproducible testing of agent behaviors across many applications.



