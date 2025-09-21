import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, colorchooser
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft, fftfreq
from mpl_toolkits.mplot3d import Axes3D

# --------------------------
# Allowed functions
# --------------------------
allowed_funcs = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
}

# --------------------------
# Signal Class
# --------------------------
class Signal:
    def __init__(self, name, equation, duration, sampling_rate, noise=0.0, color="blue", xlim=None, ylim=None):
        self.name = name
        self.equation = equation
        self.duration = duration
        self.sampling_rate = sampling_rate
        self.noise = noise
        self.color = color
        self.xlim = xlim
        self.ylim = ylim
        self.t, self.y = self.generate_signal()

    def generate_signal(self):
        try:
            t = np.linspace(0, self.duration, int(self.sampling_rate * self.duration), endpoint=False)
            eq = self.equation
            for func in allowed_funcs:
                eq = eq.replace(func, f'allowed_funcs["{func}"]')
            y = eval(eq, {"t": t, "allowed_funcs": allowed_funcs, "np": np, "pi": np.pi})
            if self.noise > 0:
                y += self.noise * np.random.normal(size=t.shape)
            return t, y
        except Exception as e:
            messagebox.showerror("Error", f"Error generating signal {self.name}:\n{e}")
            return None, None

    def check_symmetry(self):
        if np.allclose(self.y, self.y[::-1]):
            return "Even Signal"
        elif np.allclose(self.y, -self.y[::-1]):
            return "Odd Signal"
        else:
            return "Neither Even nor Odd"

# --------------------------
# Plotting Functions
# --------------------------
def plot_time(signals):
    plt.figure(figsize=(10,4))
    for sig in signals:
        plt.plot(sig.t, sig.y, label=sig.name, color=sig.color)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True, linestyle="--")
    plt.legend()
    plt.title("Time-Domain Signals")
    # Set axis limits if any signal has defined limits
    for sig in signals:
        if sig.xlim:
            plt.xlim(sig.xlim)
        if sig.ylim:
            plt.ylim(sig.ylim)
    plt.show()

def plot_fft(signals):
    plt.figure(figsize=(10,4))
    for sig in signals:
        N = len(sig.y)
        yf = fft(sig.y)
        xf = fftfreq(N, 1/sig.sampling_rate)[:N//2]
        plt.plot(xf, 2.0/N * np.abs(yf[0:N//2]), label=sig.name, color=sig.color)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.grid(True, linestyle="--")
    plt.legend()
    plt.title("Frequency-Domain Signals")
    plt.show()

def plot_3d(signals):
    fig = plt.figure(figsize=(10,5))
    ax = fig.add_subplot(111, projection='3d')
    for idx, sig in enumerate(signals):
        ax.plot(sig.t, np.full_like(sig.t, idx), sig.y, label=sig.name, color=sig.color)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Workspace")
    ax.set_zlabel("Amplitude")
    ax.set_title("3D Waveform of Signals")
    plt.legend()
    plt.show()

# --------------------------
# GUI Application
# --------------------------
class MultiSignalSimulator:
    def __init__(self, root):
        self.root = root
        self.root.title("🎵 Multi-Signal Simulator 🎵")
        self.root.geometry("650x600")
        self.root.configure(bg="#1e1e2f")
        self.signals = []

        tk.Label(root, text="Multi-Signal Workspace Simulator", font=("Helvetica", 20, "bold"), bg="#1e1e2f", fg="#f0f0f0").pack(pady=10)

        # Workspace Frame
        self.workspace_frame = tk.Frame(root, bg="#2e2e44", padx=10, pady=10)
        self.workspace_frame.pack(pady=10, fill="both", expand=True, padx=20)

        # Buttons Frame
        button_frame = tk.Frame(root, bg="#1e1e2f")
        button_frame.pack(pady=10)

        tk.Button(button_frame, text="Add Signal", command=self.add_signal, bg="#4caf50", fg="white", width=15, font=("Arial",12)).grid(row=0,column=0,padx=5,pady=5)
        tk.Button(button_frame, text="Plot Time-Domain", command=lambda: plot_time(self.signals), bg="#2196f3", fg="white", width=15, font=("Arial",12)).grid(row=0,column=1,padx=5,pady=5)
        tk.Button(button_frame, text="Plot Frequency-Domain", command=lambda: plot_fft(self.signals), bg="#f44336", fg="white", width=18, font=("Arial",12)).grid(row=0,column=2,padx=5,pady=5)
        tk.Button(button_frame, text="Plot 3D Waveform", command=lambda: plot_3d(self.signals), bg="#9c27b0", fg="white", width=15, font=("Arial",12)).grid(row=1,column=0,padx=5,pady=5)
        tk.Button(button_frame, text="Exit", command=root.quit, bg="#607d8b", fg="white", width=50, font=("Arial",12)).grid(row=2,column=0,columnspan=3,pady=10)

        # Signals List
        self.signal_listbox = tk.Listbox(self.workspace_frame, bg="#1e1e2f", fg="white", font=("Arial",12))
        self.signal_listbox.pack(fill="both", expand=True)

    def add_signal(self):
        # Ask for signal properties
        name = simpledialog.askstring("Signal Name", "Enter signal name:")
        if not name:
            return
        equation = simpledialog.askstring("Equation", "Enter signal equation in t (sin, cos, exp...):")
        if not equation:
            return
        duration = float(simpledialog.askstring("Duration", "Enter duration in seconds:", initialvalue="1"))
        sampling_rate = int(simpledialog.askstring("Sampling Rate", "Enter sampling rate (Hz):", initialvalue="1000"))
        noise = float(simpledialog.askstring("Noise", "Enter noise amplitude (0 for none):", initialvalue="0"))
        color = colorchooser.askcolor(title="Pick color for signal")[1] or "blue"
        xlim_str = simpledialog.askstring("X-axis range", "Enter X-axis range (min,max) or leave blank:")
        ylim_str = simpledialog.askstring("Y-axis range", "Enter Y-axis range (min,max) or leave blank:")

        xlim = tuple(map(float, xlim_str.split(","))) if xlim_str else None
        ylim = tuple(map(float, ylim_str.split(","))) if ylim_str else None

        sig = Signal(name, equation, duration, sampling_rate, noise, color, xlim, ylim)
        self.signals.append(sig)
        self.signal_listbox.insert(tk.END, name)

# --------------------------
# Run App
# --------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = MultiSignalSimulator(root)
    root.mainloop()
