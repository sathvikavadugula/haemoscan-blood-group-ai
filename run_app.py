import os
import threading
import time
import webbrowser
import uvicorn


def open_browser():
    time.sleep(2.0)
    webbrowser.open("http://127.0.0.1:8000")


def main():
    if not os.path.exists("static/blood_group_model.keras"):
        print("[INFO] Trained model not found yet. Run 'python train.py' first.")
    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
