import os
import threading
import requests
import json
from datetime import datetime
from flask import Flask, request, jsonify
from dotenv import load_dotenv

# Pydantic и LangChain для структурированного анализа
from pydantic import BaseModel, Field
from typing import List
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_gigachat import GigaChat

# Загружаем переменные окружения (API-ключи)
load_dotenv()


# --- Блок 1: Настройка Pydantic-схем и анализатора LLM ---

class CheckListItem(BaseModel):
    """Описывает результат проверки по одному критерию из чек-листа."""
    criterion: str = Field(description="Название критерия, например, 'Приветствие'")
    passed: bool = Field(description="Выполнен ли критерий (true/false)")
    comment: str = Field(description="Краткий комментарий, почему принято такое решение")


class ScriptComplianceCheck(BaseModel):
    """Итоговый результат проверки звонка на соответствие скрипту."""
    overall_summary: str = Field(description="Общий вывод по звонку в одном предложении")
    checklist: List[CheckListItem] = Field(description="Список проверок по каждому критерию")


def analyze_manager_speech(manager_transcript: str) -> ScriptComplianceCheck | None:
    """Анализирует речь менеджера и возвращает структурированную оценку."""
    system_prompt = (
        "Ты — система контроля качества работы оператора в колл-центре. "
        "Тебе даётся транскрипт телефонного разговора. "
        "Твоя задача — по каждому пункту чеклиста установить бинарно: выполнен критерий или нет. "
        "Оценивай строго по смыслу, а не по наличию конкретных слов. "
        "Если информация отсутствует или сомнительна — ставь 'false'. "
        "Твой ответ ДОЛЖЕН быть в формате JSON, соответствующем предоставленной схеме."
    )
    human_prompt = f"""
    Проанализируй реплики менеджера по следующему чек-листу.

    **ЧЕКЛИСТ И КРИТЕРИИ**

    1.  **Приветствие:** Оператор должен поздороваться и назвать своё имя.
        *   Пример TRUE: «Здравствуйте, меня зовут Анна».
        *   Пример FALSE: «Алло, слушаю».

    2.  **Идентификация компании:** Оператор должен назвать компанию или свою роль (например, "служба поддержки").
        *   Пример TRUE: «...компания "Рога и копыта"».
        *   Пример FALSE: Оператор представился только по имени.

    3.  **Выявление потребности:** Оператор должен задать уточняющий вопрос, чтобы понять задачу клиента.
        *   Пример TRUE: «Подскажите, чем могу помочь?»
        *   Пример FALSE: Перешёл сразу к ответу, не уточнив запрос.

    4.  **Призыв к действию (CTA):** Оператор должен подвести итог и корректно попрощаться.
        *   Пример TRUE: «Итак, мы сменили вам тариф. Хорошего дня».
        *   Пример FALSE: Просто положил трубку.

    Вот транскрипция реплик менеджера для анализа:
    ---
    {manager_transcript}
    ---
    """
    try:
        giga = GigaChat(credentials=os.getenv("GIGACHAT_API_KEY"), verify_ssl_certs=False)
        structured_giga = giga.with_structured_output(schema=ScriptComplianceCheck)
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        result = structured_giga.invoke(messages)
        return result
    except Exception as e:
        print(f"Ошибка при анализе LLM: {e}")
        return None


# --- Блок 2: Клиент для API Exolve ---

def get_transcript_by_id(call_id: str) -> str | None:
    """Делает точечный запрос к Exolve API за транскрипцией одного звонка."""
    url = "https://api.exolve.ru/statistics/call-record/v1/GetTranscribation"
    headers = {"Authorization": f"Bearer {os.getenv('EXOLVE_API_KEY')}"}
    payload = {"uid": int(call_id)}

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=20)
        response.raise_for_status()

        transcribation_data = response.json().get("transcribation", [])
        if not transcribation_data: return None

        chunks = transcribation_data[0].get("chunks", [])

        # channel_tag: 1 — звонящий, 2 — отвечающий. Нам нужен отвечающий.
        # Приводим channel_tag к строке для надежного сравнения.
        manager_speech = "\n".join([chunk['text'] for chunk in chunks if str(chunk.get('channel_tag')) == '2'])
        return manager_speech
    except requests.exceptions.RequestException as e:
        print(f"Ошибка получения транскрипции для {call_id}: {e}")
        return None


# --- Блок 3: Вывод результата в виде JSON ---

def save_result_as_json(call_id: str, manager_id: str, analysis_result: ScriptComplianceCheck):
    """Формирует и выводит итоговый JSON-объект в консоль."""
    passed_count = sum(1 for item in analysis_result.checklist if item.passed)
    score = int((passed_count / len(analysis_result.checklist)) * 100) if analysis_result.checklist else 0

    final_report = {
        "processed_at": datetime.now().isoformat(),
        "call_id": call_id,
        "manager_id": manager_id,
        "score": score,
        "summary": analysis_result.overall_summary,
        "checklist_details": analysis_result.model_dump().get('checklist', [])
    }
    print("\n--- ГОТОВЫЙ РЕЗУЛЬТАТ (JSON) ---")
    print(json.dumps(final_report, indent=2, ensure_ascii=False))
    print("--------------------------------\n")


# --- Блок 4: Веб-сервис на Flask для приема вебхуков и основная логика ---

app = Flask(__name__)
call_manager_storage = {}
storage_lock = threading.Lock()


def process_call(call_id_str: str):
    """Основная логика: достать ID, получить транскрипт, проанализировать, сохранить."""
    with storage_lock:
        manager_id = call_manager_storage.pop(call_id_str, "N/A")

    transcript_text = get_transcript_by_id(call_id_str)
    if not transcript_text:
        print(f"⚠️ Не удалось получить или обработать транскрипт для звонка {call_id_str}.")
        return

    analysis_result = analyze_manager_speech(transcript_text)
    if not analysis_result:
        print(f"⚠️ Не удалось проанализировать звонок {call_id_str}.")
        return

    save_result_as_json(call_id_str, manager_id, analysis_result)


@app.route('/exolve-webhook', methods=['POST'])
def handle_webhook():
    data = request.json
    event_type = data.get('type')
    uid = data.get('uid')

    if event_type == 'b' and uid:
        sip_id = data.get('sip_id')
        if sip_id:
            with storage_lock:
                call_manager_storage[str(uid)] = sip_id
            print(f"📞 Звонок {uid} начат менеджером {sip_id}. Связка сохранена.")

    elif event_type == 'trc' and uid:
        print(f"📄 Транскрипция для звонка {uid} готова. Запускаю обработку...")
        thread = threading.Thread(target=process_call, args=(str(uid),))
        thread.start()

    return jsonify({"status": "ok"}), 200


if __name__ == '__main__':
    # Для production используйте Gunicorn или другой WSGI-сервер
    app.run(host='0.0.0.0', port=5003)