
# DeepSchoolDeploy

Учебный репозиторий для курса **DeepSchool Lightning & CML**.  
Содержит материалы лекций и домашние задания, оформленные в виде отдельных проектов.

---

## 📂 Структура репозитория

- `Lecture/` — материалы и конспекты лекций (в разработке).
- `HW/` — домашние задания:
  - [`hw1_lightning/`](HW/hw1_lightning/) — Homework 1: переписанный train loop на PyTorch Lightning, с конфигами, Makefile и поддержкой ClearML.

---

## 🚀 Быстрый старт

### Клонирование
```bash
git clone https://github.com/<username>/DeepSchoolDeploy.git
cd DeepSchoolDeploy
````

### Навигация по проектам

* [Домашние задания (HW)](HW/)
* [Лекции (Lecture)](Lecture/)

---

## 📘 Homework 1

[HW/hw1\_lightning](HW/hw1_lightning)
Реализация первой лабораторной работы:

* Train loop на PyTorch Lightning
* Конфиг на OmegaConf
* DataModule с кешируемым скачиванием датасета
* Makefile / make.bat для удобного запуска
* Поддержка TensorBoard и (опционально) ClearML

Запуск на Windows:

```powershell
cd HW/hw1_lightning
.\make.bat train_full
```

---

## 🛠 Требования

* Python 3.10+
* Git
* (опционально) GPU или CPU

---

## ✨ Автор

Репозиторий создан для прохождения курса **DeepSchool Lightning & CML** и структурирования домашних заданий.

```


📌 Схема:  


DeepSchoolDeploy/
├─ Lecture/
├─ HW/
│   └─ hw1\_lightning/
│       ├─ configs/
│       ├─ src/
│       ├─ requirements.txt
│       ├─ Makefile
│       ├─ make.bat
│       └─ README.md    ← локальная памятка для HW1
└─ README.md            ← общий для всего репо
