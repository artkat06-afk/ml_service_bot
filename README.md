# ML сервис + Telegram бот

## Запуск

1. Установка: `pip install -r requirements.txt`
2. Создать `.env` с токеном Telegram
3. Запустить сервис: `python -m ml_service.main`
4. Запустить бота: `python -m bot.bot`

## Команды бота
- `/start` — приветствие
- `/train_mode` — включить режим обучения
- Отправить CSV — предсказание или обучение