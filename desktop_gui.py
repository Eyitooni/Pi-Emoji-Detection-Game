"""Small Tkinter desktop launcher for the Emoji Face-Off web interface."""
import os, sys, subprocess, threading, time, webbrowser, tkinter as tk
from tkinter import messagebox

ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(ROOT, ".venv", "bin", "python")
if not os.path.exists(PYTHON):
    PYTHON = sys.executable
proc = None

def start():
    global proc
    if proc and proc.poll() is None:
        webbrowser.open("http://127.0.0.1:5000")
        return
    try:
        proc = subprocess.Popen([PYTHON, os.path.join(ROOT, "app.py")], cwd=ROOT)
        status.config(text="Starting camera and game server…")
        def later():
            time.sleep(3)
            root.after(0, lambda: status.config(text="Game server: http://127.0.0.1:5000"))
            root.after(0, lambda: webbrowser.open("http://127.0.0.1:5000"))
        threading.Thread(target=later, daemon=True).start()
    except Exception as exc:
        messagebox.showerror("Could not start", str(exc))

def stop():
    global proc
    if proc and proc.poll() is None:
        proc.terminate()
    status.config(text="Server stopped.")

root = tk.Tk()
root.title("Emoji Face-Off Launcher")
root.geometry("420x280")
root.configure(bg="#0b1020")
tk.Label(root,text="✦  EMOJI FACE-OFF",font=("Arial",20,"bold"),fg="#75e7df",bg="#0b1020").pack(pady=(28,5))
tk.Label(root,text="RASPBERRY PI 5 • CAMERA ARENA",font=("Arial",9),fg="#9aa8c8",bg="#0b1020").pack(pady=3)
tk.Label(root,text="Start the Python camera server and open the game in your browser.",wraplength=340,font=("Arial",11),fg="#e8edff",bg="#0b1020").pack(pady=22)
tk.Button(root,text="LAUNCH GAME  →",command=start,bg="#7565ef",fg="white",activebackground="#9387ff",relief="flat",font=("Arial",11,"bold"),padx=24,pady=12).pack()
status=tk.Label(root,text="Ready",font=("Arial",9),fg="#8f9bb9",bg="#0b1020")
status.pack(pady=17)
tk.Button(root,text="STOP SERVER",command=stop,bg="#202945",fg="#dce4ff",relief="flat",font=("Arial",9),padx=16,pady=7).pack()
root.protocol("WM_DELETE_WINDOW",lambda:(stop(),root.destroy()))
root.mainloop()
