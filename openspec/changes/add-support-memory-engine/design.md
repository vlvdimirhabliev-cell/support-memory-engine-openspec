# Design: add-support-memory-engine

## Context

- Мотивация, Capabilities и Non-goals — в `proposal.md`.
- Рантайм: LangGraph (граф, interrupt, checkpointer), LangChain (тулы, structured output).
- Хранилище: реляционная БД (РБД) — источник истины по правам и статусам; векторный индекс — только поиск.
- Термины — в разделе «Глоссарий».

## 1. State

```python
class Contour(BaseModel):
    tenant_id: str
    space_id: str
    user_id: str
    roles: list[str]
    obo_token_ref: str                 # ссылка на OBO-токен; сам токен в State и чекпоинт не пишется

class Evidence(BaseModel):
    evidence_id: str
    kind: Literal["tool_result", "lesson", "kb_article"]
    source_ref: str
    tenant_id: str | None              # None только у урока уровня платформы
    space_id: str | None
    retrieval_score: float | None      # для lesson и kb_article
    acl_checked_at: datetime           # время повторной проверки прав в РБД

class Claim(BaseModel):
    text: str
    evidence_ids: list[str] = Field(min_length=1)

class Triage(BaseModel):
    cls: Literal["USER_ACCESS", "USER_CONFIG", "USER_DATA", "KNOWN_SCENARIO",
                 "SUSPECTED_CORE_BUG", "INSUFFICIENT_EVIDENCE"]
    cited_evidence_ids: list[str]
    confidence: float                  # считается кодом (раздел 4); поля самооценки LLM в схеме нет
    conflict: bool

class SupportState(BaseModel):
    thread_id: str                     # "{tenant_id}:{space_id}:{uuid}"
    episode_id: str
    contour: Contour
    request_text: str                  # недоверенные данные; в промпт идёт как цитата
    release_context: dict[str, str]    # компонент → текущий релиз
    evidence: list[Evidence] = []
    tool_calls: list[ToolCallRecord] = []
    triage: Triage | None = None
    missing_slots: list[str] = []
    clarify_round: int = 0
    draft: list[Claim] = []
    outcome: Literal["respond", "clarify", "escalate"] | None = None
    escalation_reason: EscalationReason | None = None
    ticket_ref: str | None = None
```

`EscalationReason`: TOOL_UNAVAILABLE | SUSPECTED_CORE_BUG | INSUFFICIENT_EVIDENCE | LOW_CONFIDENCE | EVIDENCE_CONFLICT | CLARIFY_LIMIT | UNGROUNDED | KILL_SWITCH.

## 2. Узлы и переходы

| Узел | Что делает |
|---|---|
| `load_context` | Проверяет kill switch, получает `release_context`, создаёт или продолжает Эпизод |
| `retrieve` | `search_memory` + `search_kb` с pre-filter по контуру; повторная проверка прав в РБД |
| `diagnose` | LLM выбирает тулы диагностики из разрешённого списка; результаты → Evidence `tool_result` |
| `triage` | LLM предлагает класс со ссылками на evidence; валидатор применяет правила раздела 4 |
| `draft_answer` | LLM формирует `list[Claim]` (structured output) только из `state.evidence` |
| `grounding_check` | Детерминированная проверка утверждений (раздел 4) |
| `clarify` | interrupt с вопросом по `missing_slots` |
| `escalate` | `create_handoff` через outbox, затем interrupt до действия инженера |
| `respond` | Возвращает ответ с evidence_id у каждого утверждения |

Терминальные узлы `respond`, `clarify`, `escalate` записывают Эпизод и Факты.

| Из | Условие | В |
|---|---|---|
| любой узел с вызовом тула | `ToolError` после `tool.max_retries` | `escalate` (TOOL_UNAVAILABLE) |
| `load_context` | `kill_switch.enabled` для тенанта | `escalate` (KILL_SWITCH) |
| `load_context` | иначе | `retrieve` → `diagnose` → `triage` |
| `triage` | `conflict = true` | `escalate` (EVIDENCE_CONFLICT) |
| `triage` | `cls = SUSPECTED_CORE_BUG` | `escalate` (SUSPECTED_CORE_BUG) |
| `triage` | `cls ∈ USER_* ∪ {KNOWN_SCENARIO}` | `draft_answer` |
| `triage` | `cls = INSUFFICIENT_EVIDENCE`, `missing_slots ≠ ∅`, `clarify_round < clarify.max_rounds` | `clarify` |
| `triage` | `cls = INSUFFICIENT_EVIDENCE`, `missing_slots = ∅` | `escalate` (INSUFFICIENT_EVIDENCE или LOW_CONFIDENCE) |
| `triage` | `cls = INSUFFICIENT_EVIDENCE`, `clarify_round ≥ clarify.max_rounds` | `escalate` (CLARIFY_LIMIT) |
| `draft_answer` | всегда | `grounding_check` |
| `grounding_check` | все утверждения прошли | `respond` |
| `grounding_check` | хотя бы одно не прошло | `escalate` (UNGROUNDED) |
| `clarify` | resume с ответом пользователя | `load_context`, `clarify_round += 1` |
| `escalate` | resume с действием инженера | END |

```mermaid
flowchart TD
  S([START]) --> LC[load_context]
  LC -->|kill switch| ESC[escalate]
  LC --> R[retrieve] --> D[diagnose] --> T[triage]
  R -->|ToolError| ESC
  D -->|ToolError| ESC
  T -->|USER_* / KNOWN_SCENARIO| DA[draft_answer] --> G[grounding_check]
  G -->|все утверждения подтверждены| RESP[respond] --> E([END])
  G -->|UNGROUNDED| ESC
  T -->|INSUFFICIENT_EVIDENCE, есть слоты, раунд < max| CL[clarify]
  CL -.->|interrupt → resume| LC
  T -->|SUSPECTED_CORE_BUG / конфликт / нет слотов / лимит| ESC
  ESC -.->|interrupt → resume инженера| E
```

## 3. Контракты тулов

Ошибка любого тула — `ToolError(code)`; граф обрабатывает её только переходом в `escalate`.

| Тул | Вход | Выход | Ошибки | Побочные эффекты | Идемпотентность | Права |
|---|---|---|---|---|---|---|
| `get_release_context` | components[] | компонент → релиз | UNAVAILABLE | нет | да | OBO |
| `search_memory` | query, contour, release_context | Evidence[lesson]: только VERIFIED, действующие для релиза | UNAVAILABLE | нет | да | OBO; pre-filter + проверка в РБД |
| `search_kb` | query, contour | Evidence[kb_article] | UNAVAILABLE | нет | да | OBO |
| `diag_access_self` | object_ref | confirmed, missing_role, grantor_role | UNAVAILABLE, NOT_FOUND_OR_FORBIDDEN | нет | да | OBO, scope self-diagnostics |
| `diag_config` | object_ref | confirmed, finding_code, setting_path | UNAVAILABLE, NOT_FOUND_OR_FORBIDDEN | нет | да | OBO |
| `diag_data` | object_ref | confirmed, finding_code, record_ref | UNAVAILABLE, NOT_FOUND_OR_FORBIDDEN | нет | да | OBO |
| `create_handoff` | idempotency_key, contour, episode_id, reason, evidence_ids | ticket_ref | VALIDATION_ERROR | запись в outbox; создание тикета в трекере | да, ключ = hash(thread_id, episode_id) | OBO |
| `propose_lesson_candidate` (граф извлечения) | ticket_ref, episode_ids, fact_ids, scope | lesson_id | VALIDATION_ERROR | вставка урока в статусе CANDIDATE | да, ключ = hash(ticket_ref) | ТУЗ контура эпизода |

- `NOT_FOUND_OR_FORBIDDEN` — один код для «объекта нет» и «нет прав»: существование объекта не раскрывается.
- `create_handoff` пишет запись в outbox в транзакции с Эпизодом; доставку в трекер повторяет воркер до `handoff.outbox_max_attempts`.
- Тула, переводящего урок в VERIFIED, нет: это API модуля, вызываемый из интерфейса инженера с токеном инженера.

## 4. Триаж, уверенность, grounding

Правила валидатора триажа (LLM не может повысить класс, только предложить):

- `USER_ACCESS | USER_CONFIG | USER_DATA` — есть Evidence `tool_result` от соответствующего `diag_*` с `confirmed = true`.
- `KNOWN_SCENARIO` — есть Evidence `lesson` в статусе VERIFIED, у которого `valid_from_release ≤ release_context[component] < valid_to_release`.
- `SUSPECTED_CORE_BUG` — ни один `diag_*` не подтвердил причину пользователя, нет KNOWN_SCENARIO, хотя бы один `diag_*` вернул `finding_code` класса `PLATFORM_*`.
- `conflict = true` — условия двух и более классов выполнены одновременно.
- Предложенный класс не проходит правило → `INSUFFICIENT_EVIDENCE`.
- `confidence < triage.min_confidence` → `INSUFFICIENT_EVIDENCE` с причиной LOW_CONFIDENCE.

Расчёт `confidence` (входы — только сигналы поиска и результаты тулов):

- USER_*: доля вызванных `diag_*`, результаты которых не противоречат классу.
- KNOWN_SCENARIO: `min(retrieval_signal, 1 − tool_contradiction)`.
- `retrieval_signal = 1`, если `top1 ≥ retrieval.min_score` и `top1 − top2 ≥ retrieval.min_margin`; иначе `top1 / retrieval.min_score`, ограниченное сверху 0.99.

`grounding_check` отклоняет утверждение, если выполнено любое условие:

- `evidence_ids` пуст.
- evidence_id отсутствует в `state.evidence`.
- повторная проверка прав в РБД для evidence_id отрицательна.
- оценка классификатора следования (NLI) «evidence → утверждение» ниже `grounding.min_entailment`.

Тексты `clarify` и `escalate` строятся из шаблонов и не содержат утверждений о причине проблемы.

## 5. Human-in-the-loop

- `clarify`: `interrupt({"question", "missing_slots"})`; состояние сохраняется в checkpointer под `thread_id`.
- Продолжение: `Command(resume=reply)` с тем же `thread_id`; контур нового запроса MUST совпасть с контуром чекпоинта.
- После resume граф идёт в `load_context`: OBO-токен обновляется, evidence ищутся и проверяются заново.
- Нет ответа дольше `clarify.interrupt_ttl_h` → Эпизод закрывается с исходом ABANDONED, handoff не создаётся.
- `escalate`: `create_handoff` → `interrupt({"ticket_ref"})`; повторный вход с тем же ключом возвращает тот же `ticket_ref`.
- Resume эскалации — событие трекера (тикет закрыт): записывает код решения в Эпизод и завершает граф.

## 6. Модель памяти

| Сущность | Ключевые поля | Правила |
|---|---|---|
| Эпизод | episode_id, contour, thread_id, request_text, tool_calls, triage, outcome, ticket_ref | только дополнение; request_text стирается по сроку хранения |
| Факт | fact_id, episode_id, contour, subject, predicate, object, provenance ∈ {tool_result, engineer, user_statement} | не является evidence для ответа; сырьё для урока |
| LessonLearned | lesson_id, scope_level ∈ {space, tenant, platform}, symptom, cause, resolution, components[], valid_from_release, valid_to_release, status, source_episode_ids, source_fact_ids, supersedes, verified_by, check_spec | evidence только в статусе VERIFIED |

```mermaid
stateDiagram-v2
  [*] --> CANDIDATE: граф извлечения (ТУЗ)
  CANDIDATE --> VERIFIED: инженер, тикет закрыт с кодом решения
  CANDIDATE --> REJECTED: инженер
  VERIFIED --> NEEDS_REVALIDATION: событие релиза
  NEEDS_REVALIDATION --> VERIFIED: инженер «актуален»
  NEEDS_REVALIDATION --> RETIRED: инженер «устарел»
  VERIFIED --> SUPERSEDED: новый урок VERIFIED с supersedes
  NEEDS_REVALIDATION --> SUPERSEDED: новый урок VERIFIED с supersedes
```

Граф извлечения: событие «тикет закрыт с кодом решения» → Эпизоды по `ticket_ref` → Факты → `propose_lesson_candidate` → очередь инженера.

## 7. Защита от самоотравления

- Роль ТУЗ в РБД имеет INSERT уроков только со `status = 'CANDIDATE'` и не имеет UPDATE статуса.
- VERIFIED ставит только API верификации с токеном инженера; предусловие — тикет закрыт с кодом решения.
- Фильтр `status = 'VERIFIED'` применяется в запросе к РБД и в метаданных векторного поиска, а не в промпте.
- В графе ответа нет тулов записи уроков и Фактов: фраза «запиши это как урок» в обращении не имеет исполнителя.
- CANDIDATE без хотя бы одного Факта с provenance `tool_result` или `engineer` отклоняется (VALIDATION_ERROR).
- CANDIDATE показывается только инженеру в handoff с пометкой «не проверено».

## 8. Версионность

- Область действия урока: `valid_from_release` (включительно), `valid_to_release` (не включительно, `null` = открыт), `components[]`.
- Событие релиза `{product, release, components[]}` переводит в NEEDS_REVALIDATION уроки VERIFIED с открытым `valid_to_release` и пересечением компонентов.
- Событие без списка компонентов затрагивает все уроки продукта.
- Каждый такой урок попадает в очередь перепроверки L2/L3.
- Автоподсказка: если у урока задан `check_spec`, модуль прогоняет проверку на эталонном тенанте stage нового релиза и показывает результат инженеру; статус не меняет.
- «Устарел» → RETIRED, `valid_to_release` = новый релиз.
- Supersede: новый урок ссылается на старый; при VERIFIED нового старый → SUPERSEDED; записи не удаляются.
- Мониторинг: доля уроков в NEEDS_REVALIDATION > `revalidation.alert_share` или возраст в очереди > `revalidation.max_age_days` → алерт.

## 9. Изоляция контуров

- Контур берётся из токена аутентификации, не из тела запроса.
- `thread_id` содержит `tenant_id:space_id`; несовпадение с контуром токена → отказ входного API (403) до запуска графа, запись в аудит.
- Векторный индекс: namespace на тенант плюс namespace `platform`; фильтр `space_id ∈ доступные пространства` применяется до ANN-выборки.
- Каждый найденный evidence_id проверяется в РБД по RBAC пользователя; отказ — молча исключить из State и записать в аудит.
- Отсутствие прав и отсутствие источника дают одинаковый путь графа и одинаковый ответ.
- Граф ответа работает только с OBO-токеном; ТУЗ ему недоступна.
- ТУЗ фоновых графов: чтение Эпизодов своего контура, вставка CANDIDATE, перевод в NEEDS_REVALIDATION.
- Урок `scope_level = platform`: обезличенная копия, проверка PII-сканером, одобрение инженером; ссылки на исходные Эпизоды другим тенантам не видны.

## 10. Хранение данных

- Текст Эпизода и его векторы стираются через `retention.episode_raw_ttl_days`.
- Чекпоинты стираются через `retention.checkpoint_ttl_days` после исхода.
- Запрос субъекта ПДн: стираются Эпизоды, Факты, чекпоинты и векторы по `user_id`; урок с найденными ПДн возвращается инженеру.
- Отключение тенанта: стираются все данные контура, включая уроки `space` и `tenant`; уроки `platform` остаются.

## 11. Параметры конфигурации

| Параметр | По умолчанию | Статус |
|---|---|---|
| `triage.min_confidence` | 0.7 | уточняется |
| `retrieval.top_k` | 8 | уточняется |
| `retrieval.min_score` | 0.75 | уточняется |
| `retrieval.min_margin` | 0.05 | уточняется |
| `grounding.min_entailment` | 0.8 | уточняется |
| `tool.timeout_s` | 10 | уточняется |
| `tool.max_retries` | 1 | уточняется |
| `clarify.max_rounds` | 2 | решение автора |
| `clarify.interrupt_ttl_h` | 72 | решение автора |
| `handoff.outbox_max_attempts` | 10 | уточняется |
| `revalidation.alert_share` | 0.2 | уточняется |
| `revalidation.max_age_days` | 5 | уточняется |
| `retention.episode_raw_ttl_days` | 180 | уточняется |
| `retention.checkpoint_ttl_days` | 30 | уточняется |
| `kill_switch.enabled` (на тенант) | false | — |

## Risks / Trade-offs

- Строгий grounding и правило конфликта повышают долю escalate → измеряется в теневом режиме, меняются пороги, а не правила.
- До поставки IAM self-diagnostics класс USER_ACCESS недостижим → такие обращения уходят в escalate.
- Ложные отказы NLI-классификатора дают лишние UNGROUNDED; ложные пропуски ловит eval-метрика «утверждений без источника = 0».
- Крупный релиз переполняет очередь перепроверки → алерт по `revalidation.*`, заморозка только по пересечению компонентов.

## Глоссарий

| Термин | Значение |
|---|---|
| Контур | Тройка tenant_id, space_id и роли пользователя (RBAC) |
| Эпизод | Запись об одном обращении и ходе его разбора |
| Факт | Атомарное утверждение из Эпизода с указанием происхождения |
| Урок (LessonLearned) | Обобщение «симптом → причина → решение» с областью действия |
| Evidence | Источник утверждения: результат тула, VERIFIED-урок или статья базы знаний |
| Исход | respond, clarify или escalate |
| Grounding | Требование: каждое утверждение ответа опирается на доступный пользователю evidence_id |
| OBO | Вызов от имени пользователя с его правами |
| ТУЗ | Техническая учётная запись фоновых графов, ограниченная контуром |
| Pre-filter | Фильтр по контуру, применяемый до векторной выборки |
| Handoff | Передача обращения инженеру с созданием тикета во внешнем трекере |
| Supersede | Замена урока новым с сохранением старого в истории |
| Kill switch | Флаг на тенант, переводящий все обращения в escalate |
