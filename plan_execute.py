import operator
import os
from collections.abc import Callable
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

import tools
from knowledge import search_knowledge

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

# Tools агента: розрахункові astro-tools + RAG по базі знань (Завдання 3)
AGENT_TOOLS = [*tools.ASTRO_TOOLS, search_knowledge]


def _format_results(results: list[str]) -> str:
    return '\n'.join(results) if results else '—'


def _task(state: PlanExecuteState) -> str:
    """Вихідний запит користувача (перше повідомлення): у ньому дані народження для tools."""
    messages = state.get('messages') or []
    return messages[0].content if messages else ''


# ── Planner Node ─────────────────────────────────────────────────
def make_planner(agent_tools: list) -> Callable[[PlanExecuteState], dict]:
    """Створити planner, який бачить у промпті переданий список tools."""
    tools_list = '\n'.join(f'- {t.name}: {t.description}' for t in agent_tools)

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

    return planner_node


# ── Executor Node ────────────────────────────────────────────────
# guard(tool_call) викликається перед кожним tool (використовується в HITL):
#   None   — виконати tool з аргументами від LLM;
#   dict   — виконати tool з цими аргументами (затверджені або змінені людиною);
#   рядок  — НЕ виконувати tool, записати цей рядок як результат.
ToolGuard = Callable[[dict], str | dict | None]


def make_executor(agent_tools: list, guard: ToolGuard | None = None) -> Callable[[PlanExecuteState], dict]:
    """Створити executor, що виконує один крок плану через передані tools."""
    executor_llm = llm.bind_tools(agent_tools)  # біндимо один раз, а не на кожен крок
    tools_by_name = {t.name: t for t in agent_tools}

    def run_tool_call(tc: dict) -> str:
        decision = guard(tc) if guard else None
        if isinstance(decision, str):
            return f'{tc["name"]}: {decision}'
        args = decision if isinstance(decision, dict) else tc['args']
        tool_fn = tools_by_name.get(tc['name'])
        if tool_fn is None:
            return f'{tc["name"]}: невідомий інструмент'
        try:
            return f'{tc["name"]}: {tool_fn.invoke(args)}'
        except Exception as e:  # noqa: BLE001 — помилка інструмента не має валити граф
            return f'{tc["name"]}: помилка — {e}'

    def executor_node(state: PlanExecuteState) -> dict:
        """Виконує поточний крок плану."""
        step_idx = state['current_step']
        plan = state['plan']
        if step_idx >= len(plan):
            return {'completed': True}

        step = plan[step_idx]
        response = executor_llm.invoke(
            f'Задача користувача: <<<{_task(state)}>>>\n'
            f'Ціль: {state.get("goal", "")}\n'
            f'Виконай цей крок: {step}\n'
            f'Попередні результати:\n{_format_results(state.get("results", []))}'
        )

        # Збираємо результати всіх tool calls, а не лише останнього
        result = '\n'.join(map(run_tool_call, response.tool_calls)) if response.tool_calls else response.text

        # results має reducer operator.add, тож повертаємо лише новий запис
        entry = f'Крок "{step}": {result}'
        return {
            'current_step': step_idx + 1,
            'results': [entry],
            'messages': [AIMessage(content=entry)],
        }

    return executor_node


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
        f'Задача користувача: <<<{_task(state)}>>>\n'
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
def build_graph(planner, executor) -> StateGraph:
    """Зібрати граф planner → executor → replanner → (executor | END)."""
    graph = StateGraph(PlanExecuteState)
    graph.add_node('planner', planner)
    graph.add_node('executor', executor)
    graph.add_node('replanner', replanner_node)

    graph.add_edge(START, 'planner')
    graph.add_edge('planner', 'executor')
    graph.add_edge('executor', 'replanner')
    graph.add_conditional_edges('replanner', should_end)
    return graph


planner_node = make_planner(AGENT_TOOLS)
executor_node = make_executor(AGENT_TOOLS)
graph = build_graph(planner_node, executor_node)

app = graph.compile()

conn = sqlite3.connect('agent_state.db', check_same_thread=False)
saver = SqliteSaver(conn)
app_with_memory = graph.compile(checkpointer=saver)


PREVIEW_CHARS = 400  # результати tools (XML карт) довгі — у консоль виводимо лише початок

def _preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + f'… [ще {len(text) - PREVIEW_CHARS} символів]'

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

def task_one():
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


# ── Завдання 2: persistence через SqliteSaver ────────────────────
# Демонстрація розбита на два ОКРЕМІ запуски процесу:
#   uv run python plan_execute.py task2-start   — старт двох сесій і "падіння" посередині плану
#   uv run python plan_execute.py task2-resume  — новий процес відновлює стан з agent_state.db і продовжує
SESSION_1 = {'configurable': {'thread_id': 'session-001'}, 'recursion_limit': RECURSION_LIMIT}
SESSION_2 = {'configurable': {'thread_id': 'session-002'}, 'recursion_limit': RECURSION_LIMIT}
MAX_STEPS = 1  # скільки кроків executor виконати до "падіння" процесу


def _print_update(node: str, node_update: dict | None) -> None:
    """Вивести повідомлення, які додав вузол."""
    for msg in (node_update or {}).get('messages', []):
        print(f'\n[{node}] {_preview(msg.content)}')


def _run_until_crash(task: str, config: dict) -> None:
    """Запустити граф і перервати його після MAX_STEPS кроків executor (імітація падіння)."""
    thread_id = config['configurable']['thread_id']
    saver.delete_thread(thread_id)  # чистий старт, щоб демо було відтворюваним
    print(f'\n{"-" * 80}\nСтарт {thread_id}: {task}')
    executed = 0
    # durability='sync' — checkpoint записується у файл одразу після кожного вузла
    for update in app_with_memory.stream(
            {'messages': [HumanMessage(content=task)]},
            config=config,
            stream_mode='updates',
            durability='sync',
    ):
        for node, node_update in update.items():
            _print_update(node, node_update)
            executed += node == 'executor'
        if executed >= MAX_STEPS:
            print(f'\n!!! {thread_id}: процес зупинено після {executed} кроку(ів) executor')
            return


def _print_saved_state(config: dict) -> None:
    """Показати стан сесії, прочитаний з agent_state.db."""
    thread_id = config['configurable']['thread_id']
    snapshot = app_with_memory.get_state(config)
    values = snapshot.values
    print(f'\n{"-" * 80}\nЗбережений стан {thread_id}:')
    if not values:
        print('  стан порожній (сесії з таким thread_id ще не було)')
        return
    plan = values.get('plan', [])
    print(f'  задача: {values["messages"][0].content}')
    print(f'  план: {plan}')
    print(f'  current_step: {values.get("current_step")}/{len(plan)}')
    print(f'  results: {[_preview(r) for r in values.get("results", [])]}')
    print(f'  completed: {values.get("completed", False)}')
    print(f'  наступний вузол: {snapshot.next or "— (граф завершено)"}')


def task_two_start() -> None:
    """Перший запуск: дві незалежні сесії, обидві перериваються посередині плану."""
    _run_until_crash(CASES[0], SESSION_1)
    _run_until_crash(CASES[3], SESSION_2)
    _print_saved_state(SESSION_1)
    _print_saved_state(SESSION_2)
    print('\nТепер перезапустіть програму: uv run python plan_execute.py task2-resume')


def task_two_resume() -> None:
    """Другий запуск (новий процес): відновлення session-001 з checkpoint і перевірка незалежності сесій."""
    # 1. Стан відновлено з файлу: план і результати першого запуску на місці
    _print_saved_state(SESSION_1)
    _print_saved_state(SESSION_2)

    # 2. Продовжуємо session-001: input=None означає "продовжити з останнього checkpoint",
    #    тому planner не запускається повторно, а виконання йде з наступного вузла
    print(f'\n{"-" * 80}\nПродовжую session-001 з checkpoint')
    for update in app_with_memory.stream(None, config=SESSION_1, stream_mode='updates', durability='sync'):
        for node, node_update in update.items():
            _print_update(node, node_update)

    # 3. Незалежність thread_id: session-001 завершена, session-002 лишилась на тому ж кроці,
    #    а нова сесія не бачить нічого з попередніх
    _print_saved_state(SESSION_1)
    _print_saved_state(SESSION_2)
    _print_saved_state({'configurable': {'thread_id': 'session-new'}})


if __name__ == '__main__':
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else 'task1'
    {
        'task1': task_one,
        'task2-start': task_two_start,
        'task2-resume': task_two_resume,
    }[mode]()
