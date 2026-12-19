from __future__ import annotations

import sys
import threading
import tkinter as tk
import uuid
from pathlib import Path

_ROOT_DIR = str(Path(__file__).resolve().parents[1])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.agent_tools.hitl_checkpoint import resolve_checkpoint
from src.app import handle_chat
from src.core.contracts import ChatRequest

SESSION_ID = f"ui-{uuid.uuid4().hex[:6]}"
USER_ID = "user-ui"


def run_agent(user_text: str) -> str:
    """Adapter nối giao diện Tkinter với pipeline thống nhất trong src/app.py."""
    text = user_text.strip()
    if text.startswith("/approve ") or text.startswith("/reject "):
        parts = text.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            return "Vui lòng nhập đúng cú pháp: /approve <MA_HITL> hoặc /reject <MA_HITL>"
        action, cp_id = parts[0], parts[1].strip()
        decision = "approved" if action == "/approve" else "rejected"
        res = resolve_checkpoint(cp_id, decision)  # type: ignore[arg-type]
        if not res.get("ok"):
            return f"HITL lỗi: {res.get('error')}"
        return f"HITL [{res.get('checkpoint_id')}] -> {res.get('status')}\nKết quả: {res.get('tool_result')}"

    resp = handle_chat(
        ChatRequest(session_id=SESSION_ID, user_id=USER_ID, message=text)
    )
    output = resp.reply
    if resp.hitl_checkpoint_id:
        output += f"\n\n-> Gõ /approve {resp.hitl_checkpoint_id} hoặc /reject {resp.hitl_checkpoint_id} để duyệt."
    return output


# ---------- Màu sắc & font ----------
BG = "#F2F2F7"
USER_BUBBLE = "#0B93F6"
USER_TEXT = "#FFFFFF"
BOT_BUBBLE = "#E5E5EA"
BOT_TEXT = "#000000"
ACCENT = "#0B93F6"
DISABLED = "#B0B0B8"
FONT = ("Segoe UI", 11)
HEADER_FONT = ("Segoe UI Semibold", 12)

busy = False
typing_row = None


def rounded_rect(c, x1, y1, x2, y2, r, **kw):
    pts = [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]
    return c.create_polygon(pts, smooth=True, **kw)


def scroll_to_bottom():
    root.update_idletasks()
    chat_canvas.yview_moveto(1.0)


def add_bubble(text: str, is_user: bool):
    row = tk.Frame(inner, bg=BG)
    row.pack(fill=tk.X, padx=12, pady=3)

    pad_x, pad_y = 14, 9
    max_w = int(max(chat_canvas.winfo_width(), 300) * 0.72)

    bubble = tk.Canvas(row, bg=BG, highlightthickness=0, bd=0)
    t = bubble.create_text(
        pad_x, pad_y, text=text, anchor="nw", width=max_w,
        font=FONT, fill=USER_TEXT if is_user else BOT_TEXT,
    )
    x1, y1, x2, y2 = bubble.bbox(t)
    w, h = (x2 - x1) + 2 * pad_x, (y2 - y1) + 2 * pad_y
    bubble.configure(width=w, height=h)
    shape = rounded_rect(
        bubble, 1, 1, w - 1, h - 1, 18,
        fill=USER_BUBBLE if is_user else BOT_BUBBLE, outline="",
    )
    bubble.tag_lower(shape)
    bubble.pack(side=tk.RIGHT if is_user else tk.LEFT)

    scroll_to_bottom()
    return row


def show_typing():
    global typing_row
    typing_row = add_bubble("•  •  •", is_user=False)


def hide_typing():
    global typing_row
    if typing_row is not None:
        typing_row.destroy()
        typing_row = None


def set_busy(state: bool):
    global busy
    busy = state
    send_canvas.itemconfigure(send_circle, fill=DISABLED if state else ACCENT)
    entry.configure(state="disabled" if state else "normal")
    if not state:
        entry.focus()


def send_message(event=None):
    if busy:
        return
    user_text = entry.get().strip()
    if not user_text:
        return

    entry.delete(0, tk.END)
    add_bubble(user_text, is_user=True)
    set_busy(True)
    show_typing()

    def worker():
        try:
            reply = run_agent(user_text)
        except Exception as e:
            reply = f"Lỗi: {e}"
        root.after(0, lambda: on_reply(reply))

    threading.Thread(target=worker, daemon=True).start()


def on_reply(reply: str):
    hide_typing()
    add_bubble(reply, is_user=False)
    set_busy(False)


if __name__ == "__main__":
    # ---------- Cửa sổ chính ----------
    root = tk.Tk()
    root.title("Helpdesk Agent")
    root.geometry("420x680")
    root.minsize(340, 480)
    root.configure(bg=BG)

    # Header
    header = tk.Frame(root, bg="white", height=52)
    header.pack(fill=tk.X)
    header.pack_propagate(False)
    tk.Label(
        header, text="Helpdesk Agent", bg="white", fg="#111111", font=HEADER_FONT
    ).pack(expand=True)
    tk.Frame(root, bg="#D9D9DE", height=1).pack(fill=tk.X)

    # Khu vực chat (canvas cuộn)
    chat_wrap = tk.Frame(root, bg=BG)
    chat_wrap.pack(fill=tk.BOTH, expand=True)

    chat_canvas = tk.Canvas(chat_wrap, bg=BG, highlightthickness=0, bd=0)
    chat_canvas.pack(fill=tk.BOTH, expand=True)

    inner = tk.Frame(chat_canvas, bg=BG)
    inner_id = chat_canvas.create_window((0, 0), window=inner, anchor="nw")

    inner.bind(
        "<Configure>",
        lambda e: chat_canvas.configure(scrollregion=chat_canvas.bbox("all")),
    )
    chat_canvas.bind(
        "<Configure>", lambda e: chat_canvas.itemconfigure(inner_id, width=e.width)
    )

    def on_mousewheel(event):
        if inner.winfo_reqheight() > chat_canvas.winfo_height():
            chat_canvas.yview_scroll(int(-event.delta / 120), "units")

    root.bind_all("<MouseWheel>", on_mousewheel)

    # Thanh nhập
    bottom = tk.Frame(root, bg=BG)
    bottom.pack(fill=tk.X, padx=10, pady=10)

    input_wrap = tk.Frame(
        bottom, bg="white", highlightbackground="#D1D1D6", highlightthickness=1
    )
    input_wrap.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

    entry = tk.Entry(
        input_wrap, font=FONT, relief="flat", bd=0, bg="white",
        disabledbackground="white", insertbackground="#111111",
    )
    entry.pack(fill=tk.X, padx=12, pady=9)
    entry.bind("<Return>", send_message)
    entry.focus()

    send_canvas = tk.Canvas(
        bottom, width=40, height=40, bg=BG, highlightthickness=0, cursor="hand2"
    )
    send_circle = send_canvas.create_oval(2, 2, 38, 38, fill=ACCENT, outline="")
    send_canvas.create_text(20, 20, text="➤", fill="white", font=("Segoe UI Symbol", 13))
    send_canvas.bind("<Button-1>", send_message)
    send_canvas.pack(side=tk.RIGHT)

    root.mainloop()
