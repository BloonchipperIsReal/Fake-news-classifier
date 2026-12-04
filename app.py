"""Tkinter desktop client. The model is accessed only through the HTTP API."""
import os
import threading
import tkinter as tk
from tkinter import messagebox

import requests
from requests.auth import HTTPBasicAuth
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_USER = os.getenv("API_USER", "admin")
API_TOKEN = os.getenv("API_TOKEN", "change-me")

RED = "#C62828"
DARK_RED = "#8E1717"
WHITE = "#FFFFFF"
PALE = "#FFF4F4"
TEXT = "#262626"
GREEN = "#287A43"


class FakeNewsApp:
    def __init__(self, root):
        self.root = root
        root.title("Проверка достоверности новостей")
        root.geometry("760x620")
        root.minsize(620, 540)
        root.configure(bg=WHITE)

        header = tk.Frame(root, bg=RED, height=105)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="NEWS CHECK", bg=RED, fg=WHITE,
                 font=("Arial", 22, "bold")).pack(anchor="w", padx=28, pady=(18, 2))
        tk.Label(header, text="Проверка новостей на дизинформацию и фейки",
                 bg=RED, fg=WHITE, font=("Arial", 10)).pack(anchor="w", padx=30)

        body = tk.Frame(root, bg=WHITE, padx=28, pady=22)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Текст новости", bg=WHITE, fg=TEXT,
                 font=("Arial", 13, "bold")).pack(anchor="w")

        self.text = tk.Text(body, height=12, wrap="word", font=("Arial", 11),
                            bg=PALE, fg=TEXT, relief="flat", padx=12, pady=12,
                            insertbackground=RED)
        self.text.pack(fill="both", expand=True, pady=(9, 14))

        controls = tk.Frame(body, bg=WHITE)
        controls.pack(fill="x")
        self.check_btn = tk.Button(
            controls, text="ПРОВЕРИТЬ НОВОСТЬ", command=self.check_news,
            bg=RED, fg=WHITE, activebackground=DARK_RED, activeforeground=WHITE,
            relief="flat", padx=22, pady=12, font=("Arial", 10, "bold"),
            cursor="hand2",
        )
        self.check_btn.pack(side="left")
        tk.Button(
            controls, text="Очистить", command=self.clear, bg=WHITE, fg=RED,
            activebackground=PALE, relief="solid", bd=1, padx=18, pady=11,
            font=("Arial", 10), cursor="hand2",
        ).pack(side="left", padx=10)

        self.status = tk.Label(body, text="Готово к проверке", bg=WHITE,
                               fg="#777777", font=("Arial", 9))
        self.status.pack(anchor="w", pady=(15, 4))

        self.result_box = tk.Frame(body, bg=PALE, padx=16, pady=14)
        self.result_box.pack(fill="x")
        self.result_title = tk.Label(
            self.result_box, text="Результат появится здесь",
            bg=PALE, fg=TEXT, font=("Arial", 14, "bold"),
        )
        self.result_title.pack(anchor="w")
        self.confidence = tk.Label(self.result_box, text="", bg=PALE,
                                   fg=TEXT, font=("Arial", 10))
        self.confidence.pack(anchor="w", pady=(5, 0))
        self.top_k = tk.Label(self.result_box, text="", bg=PALE,
                              fg=TEXT, font=("Arial", 9), justify="left")
        self.top_k.pack(anchor="w", pady=(5, 0))

        tk.Label(
            body,
            text="Результат отражает прогноз модели и не является независимой проверкой фактов.",
            bg=WHITE, fg="#888888", font=("Arial", 8), wraplength=680,
        ).pack(anchor="w", pady=(12, 0))

    def clear(self):
        self.text.delete("1.0", "end")
        self.result_title.config(text="Результат появится здесь", fg=TEXT)
        self.confidence.config(text="")
        self.top_k.config(text="")
        self.status.config(text="Поле очищено", fg="#777777")

    def check_news(self):
        content = self.text.get("1.0", "end").strip()
        if not content:
            messagebox.showwarning("Пустой ввод", "Введите текст новости перед проверкой.")
            return

        self.check_btn.config(state="disabled", text="ПРОВЕРКА...")
        self.status.config(text="Отправляем текст в API...", fg=RED)
        self.result_title.config(text="Выполняется анализ...", fg=TEXT)
        self.confidence.config(text="")
        self.top_k.config(text="")
        threading.Thread(
            target=self._request_prediction, args=(content,), daemon=True
        ).start()

    def _request_prediction(self, content):
        try:
            response = requests.post(
                f"{API_URL}/predict",
                json={"text": content},
                auth=HTTPBasicAuth(API_USER, API_TOKEN),
                timeout=90,
            )
            response.raise_for_status()
            self.root.after(0, self._show_result, response.json())
        except requests.RequestException as exc:
            message = "Не удалось связаться с API. Проверьте, запущен ли сервер."
            try:
                if exc.response is not None:
                    payload = exc.response.json()
                    message = payload.get("error", {}).get("message", message)
            except Exception:
                pass
            self.root.after(0, self._show_error, message)
        except Exception:
            self.root.after(0, self._show_error, "Получен некорректный ответ сервера.")

    def _show_result(self, data):
        label = data["prediction"]
        is_fake = label.lower() in ("false", "fake", "фейк", "фейковая")
        verdict = "ВЕРОЯТНО ФЕЙКОВАЯ НОВОСТЬ" if is_fake else "ВЕРОЯТНО ПРАВДИВАЯ НОВОСТЬ"
        self.result_title.config(text=verdict, fg=RED if is_fake else GREEN)
        self.confidence.config(text=f"Уверенность модели: {data['confidence']:.1%}")
        lines = ["Вероятности классов:"]
        for item in data.get("top_k", []):
            lines.append(f"• {item['class']}: {item['probability']:.1%}")
        self.top_k.config(text="\n".join(lines))
        self.status.config(text="Анализ завершён", fg=GREEN)
        self.check_btn.config(state="normal", text="ПРОВЕРИТЬ НОВОСТЬ")

    def _show_error(self, message):
        self.result_title.config(text="Не удалось выполнить проверку", fg=RED)
        self.confidence.config(text=message)
        self.top_k.config(text="")
        self.status.config(text="Ошибка", fg=RED)
        self.check_btn.config(state="normal", text="ПРОВЕРИТЬ НОВОСТЬ")


if __name__ == "__main__":
    root = tk.Tk()
    FakeNewsApp(root)
    root.mainloop()
