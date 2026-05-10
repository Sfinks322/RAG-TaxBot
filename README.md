# 🧠 RAG-система для консультации по налогам

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://python.org)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.10.x-orange)](https://www.llamaindex.ai/)
[![Google Colab](https://img.shields.io/badge/Google-Colab-yellow)](https://colab.research.google.com/)

RAG-система (Retrieval-Augmented Generation) для ответов на вопросы по налогообложению РФ на основе данных с официального сайта ФНС.

---

## 🔍 Как это работает

1. **Парсинг сайта ФНС** — сбор данных с nalog.gov.ru
2. **Создание чанков** — разбивка текста на фрагменты по 800 символов
3. **Эмбеддинги** — multilingual-e5-large (1024 измерения)
4. **Векторный индекс** — быстрый семантический поиск
5. **Fallback-словарь** — мгновенные ответы на частые вопросы
6. **Генерация** — Qwen 2.5 1.5B (локальная LLM)

---

## 🛠 Технологии

| Технология | Назначение |
|------------|------------|
| **LlamaIndex** | Фреймворк для построения RAG |
| **Qwen 2.5 1.5B** | Локальная LLM для генерации ответов |
| **multilingual-e5-large** | Модель эмбеддингов (1024d) |
| **pdfplumber + trafilatura** | Парсинг PDF и HTML |
| **Google Colab** | Среда выполнения |

---

## 📊 Метрики

| Метрика | Значение |
|---------|----------|
| Чанков в базе | 2521 |
| Точность (одиночные вопросы) | 57% (4/7) |
| Точность с fallback | 86% (6/7) |
| Галлюцинации | 14% (1/7) |
| Среднее время ответа (RAG) | 30-70 сек |
| Среднее время ответа (fallback) | <1 сек |

---

## 🚀 Быстрый старт

1. Откройте [RAG_Tax_Consultant.ipynb](RAG_Tax_Consultant.ipynb) в Google Colab
2. Запустите все ячейки по порядку
3. Задавайте вопросы в последней ячейке

---

## 🏗 Структура проекта

\\\
├── RAG_Tax_Consultant.ipynb  # Основной ноутбук
└── README.md                  # Описание проекта
\\\

---

## 👤 Автор

**Sfinks322** — [GitHub](https://github.com/Sfinks322)
