"""Reproduce the library behaviour lecture 4 ("Делегована автономія") relies on, sections 2, 6, 7 and 8.

Run from the repository root; needs no network and no API key:

    uv run python scripts/l4_behaviour.py

A scripted fake chat model stands in for the provider. Each check prints PASS or
FAIL with what was observed:
  a. what of a @tool with ToolRuntime reaches the model's tool schema;
  b. the HumanInTheLoopMiddleware interrupt, before the tool runs;
  c. reject: the tool message the model gets;
  d. edit: what the history keeps and with which arguments the tool runs;
  e. two gated calls in one step: one interrupt, a decision per call;
  f. what the third argument of a review-card description callable is;
  g. ToolCallLimitMiddleware: the blocked call and that the model continues;
  h. ModelCallLimitMiddleware with exit_behavior "end" and "error";
  i. recursion_limit in the invoke config;
  j. create_agent arguments the lecture uses;
  k. what the checkpoint keeps, and resuming with and without context=;
  l. a tool-call trace hook next to HumanInTheLoopMiddleware: which args it sees.
Service messages are library text and may change with a version; the versions
are printed first. Exit code 1 if any check fails.
"""

import importlib.metadata as md
import sys
from dataclasses import dataclass
from itertools import count
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    wrap_tool_call,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import Field

SEARCH = "search_knowledge_base"
TICKET = "create_ticket"
results: list[bool] = []
ids = count(1)


@dataclass
class Session:
    """Who is asking: set by the application from the login session, never by the model."""

    customer_id: str
    audience: Literal["customer", "operator"] = "customer"


class ScriptedModel(GenericFakeChatModel):
    """GenericFakeChatModel that accepts tools and records what it was sent."""

    received: list = Field(default_factory=list)
    bound: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound = list(tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def call(name: str, **args) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{next(ids)}", "type": "tool_call"}])


def calls(*pairs) -> AIMessage:
    """One model step asking for several actions: pairs of (name, args)."""
    return AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"call_{next(ids)}", "type": "tool_call"} for n, a in pairs])


def endless_searches():
    while True:
        yield call(SEARCH, query="ще раз")


def model(*replies) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies))


class Tools:
    """The lecture's two tools; `ran` records every actual execution with its arguments."""

    def __init__(self):
        self.ran: list[tuple[str, dict]] = []

        @tool(parse_docstring=True)
        def search_knowledge_base(query: str, runtime: ToolRuntime[Session]) -> str:
            """Search the company knowledge base for fragments that answer the customer's question.

            Args:
                query: The question in your own words. If nothing relevant was found, rephrase it and search again.
            """
            self.ran.append((SEARCH, {"query": query, "audience": runtime.context.audience}))
            return "[password-reset#how-to-reset] Натисніть «Забули пароль?»."

        @tool(parse_docstring=True)
        def create_ticket(subject: str, summary: str, runtime: ToolRuntime[Session]) -> str:
            """Create a ticket for a human operator.

            Args:
                subject: Short subject of the ticket.
                summary: What the customer asks.
            """
            self.ran.append((TICKET, {"subject": subject, "summary": summary}))
            return "Тикет t-1 створено."

        self.search, self.ticket = search_knowledge_base, create_ticket

    def names(self) -> list[str]:
        return [name for name, _ in self.ran]


def review(**config) -> HumanInTheLoopMiddleware:
    return HumanInTheLoopMiddleware(interrupt_on={TICKET: {"allowed_decisions": ["approve", "edit", "reject"], **config}})


def agent_with(m, tools: Tools, middleware=(), **kwargs):
    return create_agent(m, tools=[tools.search, tools.ticket], context_schema=Session, middleware=list(middleware), **kwargs)


def invoke(agent, payload, thread="t", **config):
    return agent.invoke(payload, {"configurable": {"thread_id": thread}, **config}, context=Session(customer_id="c-1042"))


def ask(text="Поверніть гроші за підписку") -> dict:
    return {"messages": [HumanMessage(text)]}


def check(label: str, ok: bool, observed) -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}\n        observed: {observed}")


def a_schema() -> None:
    print("\na. Tool schema: what the model sees")
    tools = Tools()
    m = model("Відповідь")
    invoke(agent_with(m, tools), ask("Як скинути пароль?"))
    schema = next(convert_to_openai_tool(t)["function"] for t in m.bound if convert_to_openai_tool(t)["function"]["name"] == SEARCH)
    props = schema["parameters"]["properties"]
    check("only `query` in the parameters (runtime is injected, not shown)", list(props) == ["query"], list(props))
    check("required == ['query']", schema["parameters"].get("required") == ["query"], schema["parameters"].get("required"))
    check(
        "Args description inside the property",
        props.get("query", {}).get("description", "").startswith("The question in your own words."),
        props.get("query", {}).get("description"),
    )
    check(
        "tool description without the Args block",
        schema["description"] == "Search the company knowledge base for fragments that answer the customer's question.",
        repr(schema["description"]),
    )


def b_interrupt() -> None:
    print("\nb. HumanInTheLoopMiddleware interrupt")
    tools = Tools()
    agent = agent_with(model(call(TICKET, subject="Повернення", summary="Клієнт просить")), tools, [review()], checkpointer=InMemorySaver())
    result = invoke(agent, ask())
    value = result["__interrupt__"][0].value if "__interrupt__" in result else {}
    check("payload has action_requests and review_configs", {"action_requests", "review_configs"} <= set(value), sorted(value))
    check("no tool has run before the decision", tools.ran == [], tools.ran)
    print(f"        payload: {value}")


def c_reject() -> None:
    print("\nc. Reject")
    tools = Tools()
    agent = agent_with(
        model(call(TICKET, subject="Повернення", summary="Клієнт просить"), "Оператор відхилив"),
        tools,
        [review()],
        checkpointer=InMemorySaver(),
    )
    invoke(agent, ask())
    result = invoke(agent, Command(resume={"decisions": [{"type": "reject", "message": "Не потрібно"}]}))
    reply = next((m for m in result["messages"] if isinstance(m, ToolMessage)), None)
    text = reply.text if reply else None
    check("a ToolMessage with status error", bool(reply) and reply.status == "error", reply and reply.status)
    check(
        "text starts with 'User rejected the tool call for `create_ticket`'",
        bool(text) and text.startswith("User rejected the tool call for `create_ticket`"),
        repr(text),
    )
    check("the tool has not run", tools.ran == [], tools.ran)


def d_edit() -> None:
    print("\nd. Edit")
    tools = Tools()
    agent = agent_with(
        model(call(TICKET, subject="Повернення", summary="Клієнт просить"), "Тикет створено"),
        tools,
        [review()],
        checkpointer=InMemorySaver(),
    )
    invoke(agent, ask())
    edited = {"subject": "Повернення коштів — білінг", "summary": "Клієнт просить повернення за жовтень"}
    result = invoke(agent, Command(resume={"decisions": [{"type": "edit", "edited_action": {"name": TICKET, "args": edited}}]}))
    asked = next(m for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls)
    check(
        "the AIMessage in history keeps the model's own args",
        asked.tool_calls[0]["args"] == {"subject": "Повернення", "summary": "Клієнт просить"},
        asked.tool_calls[0]["args"],
    )
    after = result["messages"][result["messages"].index(asked) + 1 :]
    reply = next((m for m in after if isinstance(m, ToolMessage)), None)
    check(
        "the ToolMessage carries the replacement note",
        bool(reply) and "human reviewer replaced this tool call" in reply.text,
        f"{len(after)} message(s) after it: " + ", ".join(type(m).__name__ for m in after),
    )
    if reply:
        print("        tool message text: " + reply.text.replace("\n", " / "))
    check("the tool ran with the edited args", tools.ran == [(TICKET, edited)], tools.ran)


def e_two_calls() -> None:
    print("\ne. Two gated calls in one step")
    tools = Tools()
    two = calls((TICKET, {"subject": "Перший", "summary": "a"}), (TICKET, {"subject": "Другий", "summary": "b"}))
    agent = agent_with(model(two, "Готово"), tools, [review()], checkpointer=InMemorySaver())
    result = invoke(agent, ask("Два прохання"))
    interrupts = result.get("__interrupt__", [])
    requests = interrupts[0].value["action_requests"] if interrupts else []
    check(
        "one interrupt with two action_requests",
        len(interrupts) == 1 and len(requests) == 2,
        f"{len(interrupts)} interrupt(s), {len(requests)} request(s)",
    )
    invoke(agent, Command(resume={"decisions": [{"type": "approve"}, {"type": "reject", "message": "ні"}]}))
    check("decisions [approve, reject]: only the first runs", [a["subject"] for _, a in tools.ran] == ["Перший"], tools.ran)


def f_description() -> None:
    print("\nf. Review-card description callable (tool_call, state, runtime)")
    seen = {}

    def describe_ticket(tool_call, state, runtime) -> str:
        seen["type"] = type(runtime).__name__
        context = getattr(runtime, "context", None)
        seen["customer_id"] = getattr(context, "customer_id", None)
        return f"Створити тикет «{tool_call['args']['subject']}» для клієнта {seen['customer_id']}."

    tools = Tools()
    agent = agent_with(
        model(call(TICKET, subject="Повернення", summary="Клієнт просить")),
        tools,
        [review(description=describe_ticket)],
        checkpointer=InMemorySaver(),
    )
    result = invoke(agent, ask())
    description = result["__interrupt__"][0].value["action_requests"][0]["description"]
    check(
        "runtime.context.customer_id is readable",
        seen.get("customer_id") == "c-1042",
        f"third argument: {seen.get('type')}, customer_id={seen.get('customer_id')!r}",
    )
    check("the card text is the callable's result", description.endswith("для клієнта c-1042."), repr(description))


def g_tool_limit() -> None:
    print("\ng. ToolCallLimitMiddleware(tool_name=..., run_limit=3), default behaviour")
    tools = Tools()
    m = model(*[call(SEARCH, query=f"запит {i}") for i in range(1, 5)], "Відповідаю з тим, що знайдено")
    agent = agent_with(m, tools, [ToolCallLimitMiddleware(tool_name=SEARCH, run_limit=3)], checkpointer=InMemorySaver())
    result = invoke(agent, ask("Не можу увійти в кабінет"))
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    blocked = tool_messages[-1].text if len(tool_messages) == 4 else None
    check("the 4th search does not run", tools.names() == [SEARCH] * 3, f"{len(tools.ran)} searches ran")
    check(
        "the blocked call gets the limit message",
        blocked == "Tool call limit exceeded. Do not call 'search_knowledge_base' again.",
        repr(blocked),
    )
    last = result["messages"][-1]
    check(
        "the model continues and answers",
        isinstance(last, AIMessage) and last.text == "Відповідаю з тим, що знайдено",
        f"{type(last).__name__}({last.text!r}), model calls: {len(m.received)}",
    )


def h_model_limit() -> None:
    print("\nh. ModelCallLimitMiddleware(run_limit=6)")
    tools = Tools()
    m = ScriptedModel(messages=endless_searches())
    agent = agent_with(m, tools, [ModelCallLimitMiddleware(run_limit=6, exit_behavior="end")], checkpointer=InMemorySaver())
    result = invoke(agent, ask("Не можу увійти в кабінет"))
    last = result["messages"][-1]
    check(
        'exit_behavior="end": ends with an AIMessage from the library',
        isinstance(last, AIMessage) and last.text == "Model call limits exceeded: run limit (6/6)",
        f"{type(last).__name__}({last.text!r}), model calls: {len(m.received)}",
    )

    m = ScriptedModel(messages=endless_searches())
    agent = agent_with(m, Tools(), [ModelCallLimitMiddleware(run_limit=6, exit_behavior="error")], checkpointer=InMemorySaver())
    try:
        invoke(agent, ask("Не можу увійти в кабінет"))
        raised = None
    except Exception as e:  # noqa: BLE001 - the check reports whatever comes out
        raised = e
    check(
        'exit_behavior="error": ModelCallLimitExceededError out of invoke',
        isinstance(raised, ModelCallLimitExceededError),
        f"{type(raised).__name__}: {raised}" if raised else "no exception",
    )


def i_recursion() -> None:
    print("\ni. recursion_limit in the invoke config")
    agent = agent_with(ScriptedModel(messages=endless_searches()), Tools())
    try:
        invoke(agent, ask("Не можу увійти в кабінет"), recursion_limit=5)
        raised = None
    except Exception as e:  # noqa: BLE001
        raised = e
    check("GraphRecursionError", isinstance(raised, GraphRecursionError), f"{type(raised).__name__}" if raised else "no exception")


def j_create_agent() -> None:
    print("\nj. create_agent arguments")
    m = model("Відповідь")
    try:
        agent = agent_with(m, Tools(), system_prompt="Ти — асистент техпідтримки.", checkpointer=InMemorySaver())
        invoke(agent, ask("Як скинути пароль?"))
        first = m.received[0][0]
        ok = isinstance(first, SystemMessage) and first.text == "Ти — асистент техпідтримки."
        observed = f"first message to the model: {type(first).__name__}({first.text!r})"
    except TypeError as e:
        ok, observed = False, e
    check("accepts system_prompt, context_schema and checkpointer; the prompt reaches the model", ok, observed)


def k_checkpoint() -> None:
    print("\nk. What the checkpoint keeps")
    approve = Command(resume={"decisions": [{"type": "approve"}]})
    ticket_then_search = (call(TICKET, subject="Повернення", summary="Клієнт просить"), call(SEARCH, query="строк"), "Готово")
    saver, tools = InMemorySaver(), Tools()
    agent = agent_with(model(*ticket_then_search), tools, [review()], checkpointer=saver)
    invoke(agent, ask())
    cfg = {"configurable": {"thread_id": "t"}}
    keys = sorted(agent.get_state(cfg).values)
    check("the saved state holds only the message history", keys == ["messages"], keys)
    check("the runtime context is not in the checkpoint", "c-1042" not in repr(saver.get_tuple(cfg)), "customer id searched in the checkpoint")
    invoke(agent, approve)
    check("resumed with context=: the search sees the session", (SEARCH, {"query": "строк", "audience": "customer"}) in tools.ran, tools.ran)
    tools = Tools()
    agent = agent_with(model(*ticket_then_search), tools, [review()], checkpointer=InMemorySaver())
    invoke(agent, ask())
    try:
        agent.invoke(approve, cfg)  # no context= on resume
        raised = None
    except Exception as e:  # noqa: BLE001
        raised = e
    check("resumed without context=: runtime.context is None, the search fails", isinstance(raised, AttributeError),
          f"{type(raised).__name__}: {raised}" if raised else f"no exception; ran {tools.ran}")


def l_trace_order() -> None:
    print("\nl. A tool-call trace hook and HumanInTheLoopMiddleware: list order decides which args it sees")
    edited = {"subject": "Повернення коштів за підписку", "summary": "Не користувався підпискою"}

    def run(trace_first: bool) -> dict:
        seen = []

        @wrap_tool_call
        def trace_tool(request, handler):
            seen.append(request.tool_call["args"])
            return handler(request)

        tools = Tools()
        middleware = [trace_tool, review()] if trace_first else [review(), trace_tool]
        agent = agent_with(model(call(TICKET, subject="Повернення", summary="Клієнт просить"), "Готово"), tools, middleware,
                           checkpointer=InMemorySaver())
        invoke(agent, ask())
        invoke(agent, Command(resume={"decisions": [{"type": "edit", "edited_action": {"name": TICKET, "args": edited}}]}))
        return {"traced": seen[-1] if seen else None, "ran": tools.ran[-1][1] if tools.ran else None}

    before, after = run(True), run(False)
    check("trace before review: traces the model's args while the tool ran with the edited ones",
          before["traced"]["subject"] == "Повернення" and before["ran"] == edited, before)
    check("trace after review: traces the executed (edited) args", after["traced"] == edited == after["ran"], after)


def main() -> None:
    packages = ["langchain", "langchain-core", "langgraph"]
    print("Versions: " + ", ".join(f"{p} {md.version(p)}" for p in packages))
    for step in (a_schema, b_interrupt, c_reject, d_edit, e_two_calls, f_description, g_tool_limit, h_model_limit,
                 i_recursion, j_create_agent, k_checkpoint, l_trace_order):
        try:
            step()
        except Exception as e:  # noqa: BLE001 - one broken check must not hide the others
            check(f"{step.__name__} ran to the end", False, f"{type(e).__name__}: {e}")
    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
