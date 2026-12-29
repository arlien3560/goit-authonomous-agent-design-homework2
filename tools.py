"""
Чотири tools: координати міста, натальна карта, соляр, лунар.
LLM та граф тут немає, бо вони в plan_execute.py. Цей файл лише для демонстрації та unit-тестів.
"""

import json as jsonlib
from datetime import datetime as DateTime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from kerykeion import (
    AstrologicalSubjectFactory,
    AstrologicalSubjectModel,
    ChartDataFactory,
    KerykeionException,
    PlanetaryReturnFactory,
    to_context,
)
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ── Налаштування ─────────────────────────────────────────────────
REQUEST_TIMEOUT_SECONDS = 30

GEOCODING_URL = 'https://geocoding-api.open-meteo.com/v1/search'

BIRTH_FORMAT = '%Y-%m-%d %H:%M'
MIN_YEAR = 1900
MAX_YEAR = 2100


# ── Спільні валідатори (використовуються і в hitl.py) ────────────
def check_min_length(value: str, min_length: int = 2) -> str:
    """Текстове поле має містити щонайменше min_length символів."""
    if len(value) < min_length:
        raise ValueError(f'Значення повинно містити мінімум {min_length} символи')
    return value


def parse_datetime(value: str | DateTime) -> DateTime:
    """Розібрати дату й час у форматі YYYY-MM-DD HH:MM."""
    if isinstance(value, DateTime):
        return value
    try:
        return DateTime.strptime(str(value).strip(), BIRTH_FORMAT)
    except ValueError:
        raise ValueError('Невірний формат дати. Використовуйте YYYY-MM-DD HH:MM')


# ── Pydantic-схеми ───────────────────────────────────────────────
class BirthData(BaseModel):
    """Дані народження: спільна основа для всіх трьох tools."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(description='Ім\'я особи (наприклад, "John Doe")')
    city: str = Field(description='Місто народження (наприклад, "Kyiv")')
    birth_datetime: DateTime = Field(
        description='Дата і час народження у форматі YYYY-MM-DD HH:MM '
                    '(наприклад, "1990-12-07 03:00")'
    )
    latitude: float = Field(description='Широта місця народження, від -90 до 90 (Київ: 50.4501)')
    longitude: float = Field(description='Довгота місця народження, від -180 до 180 (Київ: 30.5234)')
    timezone: str = Field(description='Часовий пояс IANA місця народження (наприклад, "Europe/Kyiv")')
    nation: str | None = Field(
        default=None,
        description='Код країни народження ISO 3166-1 alpha-2 (наприклад, "UA"). '
                    'Береться з поля country_code результату get_location',
    )

    @field_validator('name', 'city')
    @classmethod
    def text_not_empty(cls, value: str) -> str:
        return check_min_length(value)

    @field_validator('birth_datetime', mode='before')
    @classmethod
    def parse_birth_datetime(cls, value: str | DateTime) -> DateTime:
        return parse_datetime(value)

    @field_validator('birth_datetime')
    @classmethod
    def birth_in_range(cls, value: DateTime) -> DateTime:
        if value.year < MIN_YEAR:
            raise ValueError(f'Рік народження не може бути раніше {MIN_YEAR}')
        if value > DateTime.now():
            raise ValueError('Дата народження не може бути в майбутньому')
        return value

    @field_validator('latitude')
    @classmethod
    def latitude_range(cls, value: float) -> float:
        if not -90 <= value <= 90:
            raise ValueError('Широта повинна бути в межах від -90 до 90')
        return value

    @field_validator('longitude')
    @classmethod
    def longitude_range(cls, value: float) -> float:
        if not -180 <= value <= 180:
            raise ValueError('Довгота повинна бути в межах від -180 до 180')
        return value

    @field_validator('timezone')
    @classmethod
    def timezone_exists(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f'Невідомий часовий пояс "{value}". Приклад: "Europe/Kyiv"')
        return value

    @field_validator('nation')
    @classmethod
    def nation_format(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if len(value) != 2 or not value.isalpha():
            raise ValueError('Код країни має складатися з 2 літер (наприклад, "UA")')
        return value.upper()


class NatalInput(BirthData):
    """Параметри натальної карти: лише дані народження."""


class SolarReturnInput(BirthData):
    """Параметри соляра: дані народження та рік повернення."""

    return_year: int | None = Field(
        default=None,
        description='Рік, на який рахується соляр (наприклад, 2026). '
                    'Якщо не вказано, береться поточний рік',
    )

    @field_validator('return_year')
    @classmethod
    def return_year_range(cls, value: int | None) -> int | None:
        if value is not None and not MIN_YEAR <= value <= MAX_YEAR:
            raise ValueError(f'Рік повинен бути в межах від {MIN_YEAR} до {MAX_YEAR}')
        return value

    @model_validator(mode='after')
    def return_not_before_birth(self) -> 'SolarReturnInput':
        if self.return_year is not None and self.return_year < self.birth_datetime.year:
            raise ValueError('Рік соляра не може бути раніше року народження')
        return self


class LunarReturnInput(BirthData):
    """Параметри лунара: дані народження, рік та місяць повернення."""

    return_year: int | None = Field(
        default=None,
        description='Рік лунара (наприклад, 2026). Якщо не вказано, береться поточний рік',
    )
    return_month: int | None = Field(
        default=None,
        description='Місяць лунара, від 1 до 12. Якщо не вказано, береться поточний місяць',
    )

    @field_validator('return_year')
    @classmethod
    def return_year_range(cls, value: int | None) -> int | None:
        if value is not None and not MIN_YEAR <= value <= MAX_YEAR:
            raise ValueError(f'Рік повинен бути в межах від {MIN_YEAR} до {MAX_YEAR}')
        return value

    @field_validator('return_month')
    @classmethod
    def return_month_range(cls, value: int | None) -> int | None:
        if value is not None and not 1 <= value <= 12:
            raise ValueError('Місяць повинен бути в межах від 1 до 12')
        return value

    @model_validator(mode='after')
    def return_not_before_birth(self) -> 'LunarReturnInput':
        if self.return_year is not None and self.return_year < self.birth_datetime.year:
            raise ValueError('Рік лунара не може бути раніше року народження')
        return self


class LocationInput(BaseModel):
    """Параметри пошуку координат міста."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description='Назва міста будь-якою мовою (наприклад, "Kyiv" або "Львів")')
    country_code: str | None = Field(
        default=None,
        description='Необов\'язковий код країни ISO 3166-1 alpha-2 (наприклад, "UA"), '
                    'щоб відрізнити міста з однаковою назвою',
    )

    @field_validator('city')
    @classmethod
    def city_not_empty(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError('Назва міста повинна містити мінімум 2 символи')
        return value

    @field_validator('country_code')
    @classmethod
    def country_code_format(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if len(value) != 2 or not value.isalpha():
            raise ValueError('Код країни має складатися з 2 літер (наприклад, "UA")')
        return value.upper()


# ── Розрахунки через kerykeion ───────────────────────────────────
def build_subject(name: str, city: str, birth_datetime: DateTime,
                  latitude: float, longitude: float, timezone: str,
                  nation: str | None = None) -> AstrologicalSubjectModel:
    """Створити суб'єкт kerykeion (офлайн: координати й пояс передаємо самі)."""
    return AstrologicalSubjectFactory.from_birth_data(
        name=name,
        year=birth_datetime.year,
        month=birth_datetime.month,
        day=birth_datetime.day,
        hour=birth_datetime.hour,
        minute=birth_datetime.minute,
        city=city,
        nation=nation,
        lng=longitude,
        lat=latitude,
        tz_str=timezone,
        online=False,
        suppress_geonames_warning=True,
    )


def build_return_factory(subject: AstrologicalSubjectModel) -> PlanetaryReturnFactory:
    """Фабрика соляра/лунара в місці народження."""
    return PlanetaryReturnFactory(
        subject,
        city=subject.city,
        nation=subject.nation,
        lng=subject.lng,
        lat=subject.lat,
        tz_str=subject.tz_str,
        online=False,
    )


def safe_calculate(calculate) -> str:
    """Виконати розрахунок і повернути XML-контекст або зрозумілий опис помилки.

    Помилку повертаємо текстом, а не винятком, щоб агент побачив її
    як Observation і міг відреагувати.
    """
    try:
        return calculate()
    except (KerykeionException, ValueError) as error:
        return f'ПОМИЛКА РОЗРАХУНКУ: {error}'


# ── Tools ────────────────────────────────────────────────────────
@tool(args_schema=LocationInput)
def get_location(city: str, country_code: str | None = None) -> str:
    """Знайти широту, довготу та часовий пояс (IANA) міста за його назвою.

    Використовуйте ПЕРЕД get_natal, get_solar_return чи get_lunar_return,
    якщо користувач назвав місто народження, але не дав координат і
    часового поясу. Якщо місто неоднозначне, передайте country_code.
    Повертає до 5 варіантів: оберіть той, чия область (region) та країна
    збігаються зі словами користувача.

    Приклад запиту: "Я народився у Львові 7 грудня 1990 о 3:00".

    Returns:
        JSON-рядок зі списком варіантів, у кожного поля city, region, country,
        country_code, latitude, longitude, timezone, або рядок "ПОМИЛКА API: ...".
    """
    params = {'name': city, 'count': 5, 'language': 'uk', 'format': 'json'}
    if country_code:
        params['countryCode'] = country_code

    try:
        response = requests.get(GEOCODING_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        results = response.json().get('results') or []
    except (requests.RequestException, ValueError) as error:
        return f'ПОМИЛКА API: геокодування не виконано: {error}'

    # Залишаємо лише варіанти, де є все потрібне для розрахунку карти
    places = [
        {
            'city': place.get('name'),
            'region': place.get('admin1'),
            'country': place.get('country'),
            'country_code': place.get('country_code'),
            'latitude': place.get('latitude'),
            'longitude': place.get('longitude'),
            'timezone': place.get('timezone'),
        }
        for place in results
        if place.get('latitude') is not None
        and place.get('longitude') is not None
        and place.get('timezone')
    ]

    if not places:
        return f'ПОМИЛКА API: місто "{city}" не знайдено. Уточніть назву або country_code'

    return jsonlib.dumps(places, ensure_ascii=False)


@tool(args_schema=NatalInput)
def get_natal(name: str, city: str, birth_datetime: DateTime,
              latitude: float, longitude: float, timezone: str,
              nation: str | None = None) -> str:
    """Отримати натальну карту: положення планет, домів та аспекти на момент народження.

    Використовуйте, коли питають про характер, сильні та слабкі сторони,
    таланти або про карту народження загалом. Від поточної дати не залежить.
    НЕ використовуйте для прогнозу на рік чи місяць.

    Приклад запиту: "Розкажи про мою натальну карту".

    Returns:
        XML-рядок з описом натальної карти (планети, доми, аспекти,
        розподіл стихій і якостей) або рядок "ПОМИЛКА РОЗРАХУНКУ: ...".
    """
    def calculate() -> str:
        subject = build_subject(name, city, birth_datetime, latitude, longitude, timezone, nation)
        return to_context(ChartDataFactory.create_natal_chart_data(subject))

    return safe_calculate(calculate)


@tool(args_schema=SolarReturnInput)
def get_solar_return(name: str, city: str, birth_datetime: DateTime,
                     latitude: float, longitude: float, timezone: str,
                     nation: str | None = None,
                     return_year: int | None = None) -> str:
    """Отримати соляр: карту на момент повернення Сонця в натальне положення.

    Використовуйте для прогнозу на РІК (від дня народження до наступного).
    Соляр return_year починає діяти з дня народження в цьому році: якщо день
    народження ще не настав, чинним є соляр попереднього року.
    НЕ використовуйте для прогнозу на місяць.

    Приклад запиту: "Що мене чекає у 2026 році?".

    Returns:
        XML-рядок з описом соляра або рядок "ПОМИЛКА РОЗРАХУНКУ: ...".
    """
    def calculate() -> str:
        subject = build_subject(name, city, birth_datetime, latitude, longitude, timezone, nation)
        year = return_year or DateTime.now().year
        solar = build_return_factory(subject).next_return_from_date(year, 1, 1, return_type='Solar')
        return to_context(solar)

    return safe_calculate(calculate)


@tool(args_schema=LunarReturnInput)
def get_lunar_return(name: str, city: str, birth_datetime: DateTime,
                     latitude: float, longitude: float, timezone: str,
                     nation: str | None = None,
                     return_year: int | None = None,
                     return_month: int | None = None) -> str:
    """Отримати лунар: карту на момент повернення Місяця в натальне положення.

    Використовуйте для прогнозу на МІСЯЦЬ (лунар діє близько 27 днів).
    Повертається перший лунар, що починається у вказаному місяці.
    НЕ використовуйте для прогнозу на рік.

    Приклад запиту: "Який у мене буде грудень?".

    Returns:
        XML-рядок з описом лунара або рядок "ПОМИЛКА РОЗРАХУНКУ: ...".
    """
    def calculate() -> str:
        now = DateTime.now()
        subject = build_subject(name, city, birth_datetime, latitude, longitude, timezone, nation)
        lunar = build_return_factory(subject).next_return_from_date(
            return_year or now.year, return_month or now.month, 1, return_type='Lunar',
        )
        return to_context(lunar)

    return safe_calculate(calculate)


ASTRO_TOOLS = [get_location, get_natal, get_solar_return, get_lunar_return]


# ── Демонстрація та unit-тести ───────────────────────────────────
VALID_BIRTH = {
    'name': 'John Doe',
    'city': 'Kyiv',
    'birth_datetime': '1990-12-07 03:00',
    'latitude': 50.45,
    'longitude': 30.52,
    'timezone': 'Europe/Kyiv',
    'nation': 'UA',
}


def expect_invalid(schema: type[BaseModel], label: str, **overrides) -> None:
    """Перевірити, що схема відхиляє некоректні дані."""
    try:
        schema(**{**VALID_BIRTH, **overrides})
    except ValueError as error:
        message = error.errors()[0]['msg']
        print(f'  OK   {schema.__name__}: {label} -> {message}')
    else:
        raise AssertionError(f'{schema.__name__}: {label} мало бути відхилено')


def run_validation_tests() -> None:
    """Unit-тести схем: коректні дані проходять, некоректні відхиляються."""
    print('Валідація:')
    for schema in (NatalInput, SolarReturnInput, LunarReturnInput):
        schema(**VALID_BIRTH)
        print(f'  OK   {schema.__name__}: коректні дані прийнято')

    expect_invalid(NatalInput, 'порожнє місто', city='')
    expect_invalid(NatalInput, 'дата не у форматі', birth_datetime='07.12.1990')
    expect_invalid(NatalInput, 'дата в майбутньому', birth_datetime='2990-01-01 00:00')
    expect_invalid(NatalInput, 'широта 120', latitude=120)
    expect_invalid(NatalInput, 'довгота -200', longitude=-200)
    expect_invalid(NatalInput, 'неіснуючий пояс', timezone='Europe/Nowhere')
    expect_invalid(NatalInput, 'код країни "UKR"', nation='UKR')
    expect_invalid(SolarReturnInput, 'рік до народження', return_year=1980)
    expect_invalid(SolarReturnInput, 'рік 3000', return_year=3000)
    expect_invalid(LunarReturnInput, 'місяць 13', return_month=13)
    expect_invalid(LunarReturnInput, 'рік до народження', return_year=1980)

    for label, arguments in (('порожнє місто', {'city': ''}),
                             ('код країни "UKR"', {'city': 'Kyiv', 'country_code': 'UKR'})):
        try:
            LocationInput(**arguments)
        except ValueError as error:
            print(f'  OK   LocationInput: {label} -> {error.errors()[0]["msg"]}')
        else:
            raise AssertionError(f'LocationInput: {label} мало бути відхилено')


def run_tool_demo() -> None:
    """Окремий виклик кожного tool (get_location потребує інтернету)."""
    print('Виклики tools:')
    print(f'  get_location: {get_location.invoke({"city": "Lviv", "country_code": "UA"})}')
    print(f'  get_location: {get_location.invoke({"city": "Qwertyuiopgrad"})}')
    calls = [
        (get_natal, VALID_BIRTH),
        (get_solar_return, {**VALID_BIRTH, 'return_year': 2026}),
        (get_lunar_return, {**VALID_BIRTH, 'return_year': 2026, 'return_month': 12}),
    ]
    for astro_tool, arguments in calls:
        result = astro_tool.invoke(arguments)
        print(f'  {astro_tool.name}: {result[:300]}')


if __name__ == '__main__':
    run_validation_tests()
    run_tool_demo()