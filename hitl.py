"""Завдання 4: Human-in-the-Loop для ризикового tool через interrupt().

Planner, executor, граф і checkpointer беремо з plan_execute.py, валідатори з tools.py.
Тут ризиковий tool, guard, який зупиняє граф перед його виконанням, і демонстрація:
    uv run python hitl.py        — сценарії approve / reject / edit з перевіркою результату
    uv run python hitl.py ask    — рішення приймає людина в консолі
"""

from datetime import datetime as DateTime

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, field_validator

from plan_execute import AGENT_TOOLS, RECURSION_LIMIT, _preview, build_graph, make_executor, make_planner, saver
from tools import BIRTH_FORMAT, check_min_length, parse_datetime


# ── Ризиковий tool ───────────────────────────────────────────────
class ConsultationInput(BaseModel):
    """Параметри платної консультації з астрологом."""

    model_config = ConfigDict(str_strip_whitespace=True)

    client_name: str = Field(description="Ім'я клієнта (наприклад, \"Олена\")")
    consultation_datetime: DateTime = Field(
        description='Дата і час консультації у форматі YYYY-MM-DD HH:MM (наприклад, "2027-01-15 18:00")'
    )
    topic: str = Field(description='Тема консультації (наприклад, "кар\'єра за соляром 2027")')
    price_uah: float = Field(description='Вартість консультації в гривнях, більше 0')

    @field_validator('client_name', 'topic')
    @classmethod
    def text_not_empty(cls, value: str) -> str:
        return check_min_length(value)

    @field_validator('consultation_datetime', mode='before')
    @classmethod
    def parse_consultation_datetime(cls, value: str | DateTime) -> DateTime:
        return parse_datetime(value)

    @field_validator('consultation_datetime')
    @classmethod
    def in_future(cls, value: DateTime) -> DateTime:
        if value <= DateTime.now():
            raise ValueError('Консультацію можна забронювати лише на майбутню дату')
        return value

    @field_validator('price_uah')
    @classmethod
    def price_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError('Вартість повинна бути більше 0')
        return value


@tool(args_schema=ConsultationInput)
def book_consultation(client_name: str, consultation_datetime: DateTime,
                      topic: str, price_uah: float) -> str:
    """Забронювати й оплатити консультацію з астрологом.

    Викликайте одразу, щойно користувач просить записатися на консультацію й назвав
    дату, тему та вартість. Перед виконанням система АВТОМАТИЧНО запитує підтвердження
    в людини, тому НЕ просіть підтвердження самостійно й не додавайте для цього кроків плану.

    Returns:
        Рядок з підтвердженням бронювання.
    """
    when = consultation_datetime.strftime(BIRTH_FORMAT)
    return f'Заброньовано: {client_name}, {when}, тема "{topic}", сплачено {price_uah:.2f} грн'


# ── HITL guard ───────────────────────────────────────────────────
RISKY_TOOLS = {book_consultation.name}  # набір ризикових tools
HITL_TOOLS = [*AGENT_TOOLS, book_consultation]


def approval_guard(tc: dict) -> str | dict | None:
    """Перед ризиковим tool зупинити граф і дочекатися рішення людини.

    Відповідь людини (значення Command(resume=...)):
        {'approved': True, 'args': {...}}       — approve/edit: виконати з цими аргументами
        {'approved': False, 'reason': '...'}    — reject: tool НЕ виконується

    Повертає: None — безпечний tool, dict — аргументи для виконання, рядок — відмова.
    """
    if tc['name'] not in RISKY_TOOLS:
        return None

    # ── INTERRUPT: зупинити граф і показати людині деталі дії ────
    approval = interrupt({
        'action': tc['name'],
        'args': tc['args'],
        'message': (
            f'Підтвердіть ризикову дію:\n'
            f'Tool: {tc["name"]}\n'
            f'Параметри: {tc["args"]}'
        ),
    })

    if isinstance(approval, dict) and approval.get('approved'):
        # Після resume вузол executor виконується заново, разом із викликом LLM,
        # і вона може згенерувати інші параметри. Тому виконуємо саме ті аргументи,
        # які людина бачила й затвердила (або змінила — сценарій edit).
        return approval.get('args') or tc['args']
    reason = approval.get('reason', '') if isinstance(approval, dict) else ''
    return f'відхилено оператором, дію не виконано. Причина: {reason or "—"}'


# Planner має бачити ризиковий tool, щоб могти включити його в план;
# executor — той самий, що в plan_execute, але з guard перед кожним tool call
planner_with_hitl = make_planner(HITL_TOOLS)
executor_with_hitl = make_executor(HITL_TOOLS, guard=approval_guard)

# ── Граф з HITL ──────────────────────────────────────────────────
# Той самий граф, що в plan_execute, але з HITL-вузлами.
# Checkpointer обов'язковий: interrupt() зберігає стан, а resume продовжує з нього
app_hitl = build_graph(planner_with_hitl, executor_with_hitl).compile(checkpointer=saver)

HITL_TASK = (
    'Мене звати Олена, я народилася 15 березня 1995 року о 14:20 у Львові. '
    'Запиши мене на консультацію з астрологом 2027-01-20 о 18:00 на тему "кар\'єра", вартість 1500 грн.'
)
EDITED_DATETIME = '2027-01-22 18:00'  # сценарій edit: людина переносить консультацію
MAX_INTERRUPTS = 3  # після reject replanner може спробувати ще раз — обмежуємо кількість питань


def _stream(graph_input, config: dict) -> dict | None:
    """Виконувати граф до кінця або до interrupt; повернути payload interrupt або None."""
    for update in app_hitl.stream(graph_input, config=config, stream_mode='updates'):
        for node, node_update in update.items():
            if node == '__interrupt__':
                return node_update[0].value
            for msg in (node_update or {}).get('messages', []):
                print(f'\n[{node}] {_preview(msg.content)}')
    return None


def run_with_hitl(task: str, thread_id: str, decide) -> list[str]:
    """Запустити агента; на кожному interrupt спитати decide(payload) і продовжити через Command(resume)."""
    config = {'configurable': {'thread_id': thread_id}, 'recursion_limit': RECURSION_LIMIT}
    saver.delete_thread(thread_id)  # чистий старт, щоб демо було відтворюваним
    print(f'\n{"=" * 80}\n[{thread_id}] Питання: {task}')

    payload = _stream({'messages': [HumanMessage(content=task)]}, config)
    for _ in range(MAX_INTERRUPTS):
        if payload is None:
            break
        # Граф зупинений: стан збережено в agent_state.db, наступний вузол — executor
        snapshot = app_hitl.get_state(config)
        print(f'\n>>> INTERRUPT (наступний вузол: {snapshot.next})\n{payload["message"]}')
        decision = decide(payload)
        print(f'>>> Рішення людини: {decision}')
        payload = _stream(Command(resume=decision), config)
    else:
        if payload is not None:
            print(f'\n!!! Ліміт підтверджень ({MAX_INTERRUPTS}) вичерпано, граф лишається на паузі')

    return app_hitl.get_state(config).values.get('results', [])


# ── Рішення людини для автоматичних сценаріїв ────────────────────
def approve(payload: dict) -> dict:
    return {'approved': True, 'args': payload['args']}


def reject(payload: dict) -> dict:
    return {'approved': False, 'reason': 'Клієнт передумав, консультація не потрібна'}


def edit(payload: dict) -> dict:
    return {'approved': True, 'args': {**payload['args'], 'consultation_datetime': EDITED_DATETIME}}


def ask_human(payload: dict) -> dict:
    """Рішення приймає людина в консолі."""
    answer = input('Підтвердити? [y — так / n — ні]: ').strip().lower()
    if answer in ('y', 'yes', 'т', 'так'):
        return approve(payload)
    return {'approved': False, 'reason': input('Причина відмови: ').strip()}


def _booked(results: list[str]) -> list[str]:
    return [r for r in results if 'Заброньовано:' in r]


def run_demo() -> None:
    """Сценарії approve / reject / edit і перевірка, чи виконався ризиковий tool."""
    approved = run_with_hitl(HITL_TASK, 'hitl-approve', approve)
    rejected = run_with_hitl(HITL_TASK, 'hitl-reject', reject)
    edited = run_with_hitl(HITL_TASK, 'hitl-edit', edit)

    checks = {
        'approve: book_consultation виконано': bool(_booked(approved)),
        'reject: book_consultation НЕ виконано': not _booked(rejected),
        'reject: агент отримав відмову в results': any('відхилено оператором' in r for r in rejected),
        'edit: виконано зі зміненою датою': any(EDITED_DATETIME in r for r in _booked(edited)),
    }
    print(f'\n{"=" * 80}\nПідсумок:')
    for name, ok in checks.items():
        print(f'  {"OK  " if ok else "FAIL"} {name}')


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'ask':
        run_with_hitl(HITL_TASK, 'hitl-ask', ask_human)
    else:
        run_demo()
