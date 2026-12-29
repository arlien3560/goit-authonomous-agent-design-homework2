import operator
import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import tools

load_dotenv()


# ── Structured Output Models ─────────────────────────────────────
class Plan(BaseModel):
    """План виконання задачі."""
    goal: str = Field(description='Коротке формулювання цілі користувача')
    steps: list[str] = Field(description='Список кроків для досягнення цілі')


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""
    action: Literal['continue', 'replan', 'finish'] = Field(
        description='continue=виконати наступний крок, replan=змінити план, finish=завершити'
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description='Нові кроки, що залишились до виконання (тільки якщо action=replan)',
    )
    reasoning: str = Field(description='Пояснення рішення')


# ── State ────────────────────────────────────────────────────────
class PlanExecuteState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], operator.add]
    goal: str
    plan: list[str]          # кроки, що залишились/поточні
    current_step: int        # індекс поточного кроку в plan (0-indexed)
    replan_count: int             # лічильник перепланувань (для обмеження циклів)
    results: Annotated[list[str], operator.add]  # результати виконаних кроків
    completed: bool


# ── LLM ──────────────────────────────────────────────────────────
llm = ChatOpenAI(
    base_url='https://openrouter.ai/api/v1',
    api_key=os.getenv('OPENROUTER_API_KEY'),
    model='openai/gpt-6-luna',
    temperature=1,
)
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)
executor_llm = llm.bind_tools(tools.ASTRO_TOOLS)  # біндимо один раз, а не на кожен крок

tools_by_name = {t.name: t for t in tools.ASTRO_TOOLS}
tools_list = '\n'.join(f'- {t.name}: {t.description}' for t in tools.ASTRO_TOOLS)


def _format_results(results: list[str]) -> str:
    return '\n'.join(results) if results else '—'


# ── Planner Node ─────────────────────────────────────────────────
def planner_node(state: PlanExecuteState) -> dict:
    """Генерує план виконання задачі."""
    messages = state.get('messages') or []
    task = messages[0].content if messages else ''
    plan = planner_llm.invoke(
        input=f'Створи план для виконання задачі: <<<{task}>>>\n'
        f'Доступні інструменти:\n{tools_list}\n'
        f'Розбий на 2-5 конкретних кроків. Кожен крок має викликати один із доступних інструментів.'
    )
    return {
        'goal': plan.goal,
        'plan': plan.steps,
        'current_step': 0,
        'completed': False,
        'messages': [AIMessage(content='План:\n' + '\n'.join(f'{i}. {s}' for i, s in enumerate(plan.steps, 1)))],
    }


# ── Executor Node ────────────────────────────────────────────────
def _run_tool_calls(tool_calls: list[dict]) -> list[str]:
    outputs = []
    for tc in tool_calls:
        tool_fn = tools_by_name.get(tc['name'])
        if tool_fn is None:
            outputs.append(f'{tc["name"]}: невідомий інструмент')
            continue
        try:
            outputs.append(f'{tc["name"]}: {tool_fn.invoke(tc["args"])}')
        except Exception as e:  # noqa: BLE001 — помилка інструмента не має валити граф
            outputs.append(f'{tc["name"]}: помилка — {e}')
    return outputs


def executor_node(state: PlanExecuteState) -> dict:
    """Виконує поточний крок плану."""
    step_idx = state['current_step']
    plan = state['plan']
    if step_idx >= len(plan):
        return {'completed': True}

    step = plan[step_idx]
    response = executor_llm.invoke(
        f'Ціль: {state.get("goal", "")}\n'
        f'Виконай цей крок: {step}\n'
        f'Попередні результати:\n{_format_results(state.get("results", []))}'
    )

    # Збираємо результати всіх tool calls, а не лише останнього
    result = '\n'.join(_run_tool_calls(response.tool_calls)) if response.tool_calls else response.text

    entry = f'Крок "{step}": {result}'
    return {
        'current_step': step_idx + 1,
        'results': [entry],
        'messages': [AIMessage(content=entry)],
    }


# ── Replanner Node ───────────────────────────────────────────────
MAX_REPLANS = 5  # максимум перепланувань за один запуск
# Кожен крок = 2 супершаги (executor + replanner), + planner.
# Запас на до 5 кроків у початковому плані та в кожному з MAX_REPLANS перепланувань.
RECURSION_LIMIT = 1 + 2 * 5 * (MAX_REPLANS + 1)


def _final_answer(state: PlanExecuteState) -> AIMessage:
    """Формує фінальну відповідь користувачу на основі результатів кроків."""
    messages = state.get('messages') or []
    task = messages[0].content if messages else ''
    response = llm.invoke(
        f'Задача користувача: <<<{task}>>>\n'
        f'Результати виконаних кроків:\n{_format_results(state.get("results", []))}\n\n'
        f'Сформулюй фінальну відповідь користувачу на основі цих результатів.'
    )
    return AIMessage(content=response.text)


def replanner_node(state: PlanExecuteState) -> dict:
    """Вирішує: продовжити, перепланувати або завершити."""
    plan = state['plan']
    step_idx = state['current_step']
    if step_idx >= len(plan):
        return {
            'completed': True,
            'messages': [AIMessage(content='Завершено: усі кроки плану виконано'), _final_answer(state)],
        }

    decision = replanner_llm.invoke(
        f'Ціль: {state.get("goal", "")}\n'
        f'Виконані кроки: {plan[:step_idx]}\n'
        f'Результати:\n{_format_results(state.get("results", []))}\n'
        f'Залишилось: {plan[step_idx:]}\n'
        f'Рішення: continue (наступний крок), replan (змінити кроки, що залишились), finish (ціль досягнута)?'
    )

    if decision.action == 'finish':
        return {
            'completed': True,
            'messages': [AIMessage(content=f'Завершено: {decision.reasoning}'), _final_answer(state)],
        }
    replan_count = state.get('replan_count', 0)
    if decision.action == 'replan' and decision.updated_steps:
        if replan_count >= MAX_REPLANS:
            # ліміт вичерпано — продовжуємо поточний план замість нового replan
            return {'messages': [AIMessage(content=f'Ліміт перепланувань ({MAX_REPLANS}) вичерпано, продовжую поточний план')]}
        return {
            'plan': decision.updated_steps,
            'current_step': 0,
            'replan_count': replan_count + 1,
            'messages': [AIMessage(
                content=f'Перепланування {replan_count + 1}/{MAX_REPLANS}: {decision.reasoning}\n'
                        'Новий план:\n' + '\n'.join(f'{i}. {s}' for i, s in enumerate(decision.updated_steps, 1))
            )],
        }
    return {'messages': [AIMessage(content=f'Продовжую: {decision.reasoning}')]}  # continue


# ── Router ───────────────────────────────────────────────────────
def should_end(state: PlanExecuteState) -> Literal['executor', '__end__']:
    return END if state.get('completed') else 'executor'


# ── Граф ─────────────────────────────────────────────────────────
graph = StateGraph(PlanExecuteState)
graph.add_node('planner', planner_node)
graph.add_node('executor', executor_node)
graph.add_node('replanner', replanner_node)

graph.add_edge(START, 'planner')
graph.add_edge('planner', 'executor')
graph.add_edge('executor', 'replanner')
graph.add_conditional_edges('replanner', should_end)

app = graph.compile()

PREVIEW_CHARS = 400  # результати tools (XML карт) довгі — у консоль виводимо лише початок


def _preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + f'… [ще {len(text) - PREVIEW_CHARS} символів]'


if __name__ == '__main__':
    CASES = [
        # простий: усі дані є, одне питання про характер → get_location + get_natal
        'Мене звати Олена, я народилася 15 березня 1995 року о 14:20 у Львові. Опиши мій характер.',
        # середній: немає часу народження → перевірка, як план/replan впорається з неповними даними
        'Я Марія, народилася 21 вересня 1992 року в Києві, точного часу не знаю. Які в мене таланти?',
        # складний: дві особи → дві пари get_location + get_natal і порівняння
        ('Порівняй характери: я — Ігор, 12 січня 1985 року о 08:10, Дніпро; моя дружина — Світлана, '
         '30 серпня 1987 року о 17:35, Харків. У чому ми схожі, а в чому відрізняємось?'),
        # складний: питання про прогноз → get_location + get_natal + get_solar_return
        ('Я народився 7 грудня 1990 року в 03:00 у місті Одесі. Хочу зробити для себе аналіз '
         'своєї особистості та прогноз на 2026-2027 рік. Найцікавіше дізнатись саме про особисте '
         'життя та кар’єру.'),
    ]

    for case in CASES:
        print('\n' + '=' * 80)
        print(f'Питання: {case}')
        # stream_mode='updates' віддає оновлення state після кожного вузла,
        # тож видно генерацію плану, виконання кожного кроку та рішення replanner
        for update in app.stream(
            {'messages': [HumanMessage(content=case)]},
            config={'recursion_limit': RECURSION_LIMIT},
            stream_mode='updates',
        ):
            for node, node_update in update.items():
                messages = (node_update or {}).get('messages', [])
                if not messages:
                    continue
                *steps, last = messages
                for msg in steps:
                    print(f'\n[{node}] {_preview(msg.content)}')
                if node == 'replanner' and node_update.get('completed'):
                    print(f'\nВідповідь:\n{last.content}')
                else:
                    print(f'\n[{node}] {_preview(last.content)}')
