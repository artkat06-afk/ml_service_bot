import os
import requests
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
ML_API_URL = os.getenv("ML_API_URL", "http://localhost:8000")

# Словарь для хранения состояния (не функция!)
user_train_mode = {}


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Бот работает! Отправьте CSV-файл с колонкой price\n"
        "/train_mode — следующий CSV обучит модель"
    )


async def train_mode(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_train_mode[user_id] = True
    await update.message.reply_text("Режим обучения ВКЛЮЧЁН. Теперь отправьте CSV файл.")


async def handle_csv(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    document = update.message.document

    if not document.file_name.endswith('.csv'):
        await update.message.reply_text("Отправьте CSV файл")
        return

    # Скачиваем файл
    file = await document.get_file()
    file_data = await file.download_as_bytearray()

    # Проверяем, включён ли режим обучения для этого пользователя
    is_train = user_train_mode.pop(user_id, False)
    endpoint = "/train" if is_train else "/predict"

    files = {"file": (document.file_name, file_data, "text/csv")}
    try:
        response = requests.post(f"{ML_API_URL}{endpoint}", files=files, timeout=30)
        result = response.json()

        if response.status_code != 200:
            await update.message.reply_text(f"Ошибка сервиса: {result}")
            return

        if is_train:
            metric = result.get('metric')
            msg = f"✅ Модель обучена!\nROC-AUC: {metric}"
        else:
            preds = result.get('predictions', [])
            if preds:
                msg = f"🎯 Предсказания: {', '.join(str(round(p, 3)) for p in preds[:5])}"
            else:
                msg = f"Ответ сервиса: {result}"

        await update.message.reply_text(msg)

    except requests.exceptions.ConnectionError:
        await update.message.reply_text("❌ Не удалось подключиться к ML-сервису. Проверьте, запущен ли он.")
    except Exception as e:
        await update.message.reply_text(f"❌ Ошибка: {e}")


def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("train_mode", train_mode))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_csv))

    print("Бот запущен и готов к работе...")
    app.run_polling()


if __name__ == "__main__":
    main()