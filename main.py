import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk


class RecognitionSystem:
    def __init__(self, m: int, N: int, l: int):
        self.m = m
        self.N = N
        self.l = l
        self.Y = []
        self.X = []
        self.step_KD = 25
        self.base_center = None
        self.VD = None
        self.ND = None
        self.base = 1
        self.EV = []
        self.PARA = []
        self.SK = None       # масив [2 x N] для поточного класу та сусіда
        self.SK_PARA = None  # масив [2 x N], де поточним є найближчий сусід
        self.isteached = False

    def new_input_description(self, matrices_2d: list[np.ndarray]):
        self.Y = matrices_2d
        self.X = []
        self.EV = []
        self.PARA = []
        self.SK = None
        self.SK_PARA = None
        self.isteached = False
        return self.Y

    def teach(self, base_class: int = 1, step_kd: int = 25):
        if not self.Y:
            raise ValueError("Спочатку завантажте зображення класів!")
        if len(self.Y) < 2:
            raise ValueError("Для пошуку сусіднього класу потрібно щонайменше 2 класи.")
        if not (1 <= base_class <= len(self.Y)):
            raise ValueError(f"Базовий клас має бути в межах 1..{len(self.Y)}.")
        if not (0 <= step_kd <= 255):
            raise ValueError("Крок delta має бути в межах 0..255.")

        self.base = base_class
        self.step_KD = step_kd

        base_matrix = self.Y[self.base - 1].astype(np.float64)
        self.base_center = np.mean(base_matrix, axis=0)

        self.ND = self.base_center - self.step_KD
        self.VD = self.base_center + self.step_KD

        self.X = []
        self.EV = []
        for mat in self.Y:
            m_float = mat.astype(np.float64)
            bin_mat = ((m_float > self.ND) & (m_float < self.VD)).astype(np.int32)
            self.X.append(bin_mat)

            col_means = np.mean(bin_mat, axis=0)
            ev_vec = (col_means > 0.5).astype(np.int32)
            self.EV.append(ev_vec)

        # Визначаємо найближчий сусідній клас для кожного класу за відстанню між EV
        self.PARA = []
        for i in range(len(self.EV)):
            best_j = None
            best_dist = float("inf")
            for j in range(len(self.EV)):
                if i == j:
                    continue
                dist = int(np.sum(self.EV[i] != self.EV[j]))
                if dist < best_dist:
                    best_dist = dist
                    best_j = j
            self.PARA.append(best_j)

        curr_idx = self.base - 1
        neighbor_idx = self.PARA[curr_idx]

        # Завдання 1: SK[1..2, 1..N]
        self.SK = self._compute_sk_matrix(center_idx=curr_idx, other_idx=neighbor_idx)

        # Завдання 2: SK_PARA[1..2, 1..N] (поточним стає найближчий сусід)
        self.SK_PARA = self._compute_sk_matrix(center_idx=neighbor_idx, other_idx=curr_idx)

        self.isteached = True
        return self.SK, self.SK_PARA

    def _compute_sk_matrix(self, center_idx: int, other_idx: int) -> np.ndarray:
        """
        Повертає масив розміру [2, N]:
        рядок 0 (SK[1, i]) — сума кодових відстаней від центру center_idx до його реалізацій по ознаці i;
        рядок 1 (SK[2, i]) — сума кодових відстаней від центру center_idx до реалізацій other_idx по ознаці i.
        """
        center_vec = self.EV[center_idx]
        own_bin = self.X[center_idx]
        other_bin = self.X[other_idx]

        # Кодова відстань кожної реалізації (рядок матриці) до еталона центру по кожній ознаці (стовпцю)
        # Для бінарного вектора відстань по координаті i — це |x_{j,i} - ev_i|
        diff_own = np.abs(own_bin - center_vec[np.newaxis, :])
        diff_other = np.abs(other_bin - center_vec[np.newaxis, :])

        sk1 = np.sum(diff_own, axis=0).astype(np.int32)
        sk2 = np.sum(diff_other, axis=0).astype(np.int32)
        return np.vstack([sk1, sk2])

    def sample_distances_to_centers(self, idx_a: int, idx_b: int):
        """
        Повертає для кожної реалізації класу idx_a та idx_b загальну кодову відстань (Хеммінга)
        до еталону idx_a та еталону idx_b для побудови карти SK_MAP.
        """
        ev_a = self.EV[idx_a]
        ev_b = self.EV[idx_b]

        d_a_to_a = np.sum(self.X[idx_a] != ev_a[np.newaxis, :], axis=1).astype(np.float64)
        d_a_to_b = np.sum(self.X[idx_a] != ev_b[np.newaxis, :], axis=1).astype(np.float64)

        d_b_to_a = np.sum(self.X[idx_b] != ev_a[np.newaxis, :], axis=1).astype(np.float64)
        d_b_to_b = np.sum(self.X[idx_b] != ev_b[np.newaxis, :], axis=1).astype(np.float64)

        return (d_a_to_a, d_a_to_b), (d_b_to_a, d_b_to_b)


def load_brightness_matrix(path: str) -> tuple[np.ndarray, tuple[int, int]]:
    img = Image.open(path).convert("L")
    width, height = img.size
    matrix = np.array(img, dtype=np.int32)
    return matrix, (width, height)


class Lab14Window:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Лабораторна робота № 14 — Варіант 4")
        self.tk_images = []
        self.model: RecognitionSystem | None = None

        top_frame = tk.Frame(root)
        top_frame.pack(pady=8)

        tk.Label(top_frame, text="Класів:").grid(row=0, column=0, padx=4)
        self.classes_entry = tk.Entry(top_frame, width=6)
        self.classes_entry.insert(0, "2")
        self.classes_entry.grid(row=0, column=1, padx=4)

        tk.Label(top_frame, text="Поточний клас:").grid(row=0, column=2, padx=4)
        self.base_entry = tk.Entry(top_frame, width=6)
        self.base_entry.insert(0, "1")
        self.base_entry.grid(row=0, column=3, padx=4)

        tk.Label(top_frame, text="Крок delta (0..255):").grid(row=0, column=4, padx=4)
        self.delta_entry = tk.Entry(top_frame, width=6)
        self.delta_entry.insert(0, "25")
        self.delta_entry.grid(row=0, column=5, padx=4)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=4)

        tk.Button(
            btn_frame,
            text="1. Завантажити зображення",
            command=self.on_load_images
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame,
            text="2. Розрахувати SK та SK_PARA",
            command=self.on_compute_sk
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame,
            text="3. Відкрити карту SK_MAP",
            command=self.on_show_sk_map
        ).pack(side="left", padx=5)

        self.stats_label = tk.Label(root, text="Зображення ще не завантажено", justify="left")
        self.stats_label.pack(pady=5)

        self.preview_frame = tk.Frame(root)
        self.preview_frame.pack(pady=6)

        self.result_text = tk.Text(root, height=14, width=95)
        self.result_text.pack(padx=10, pady=6)

    def clear_previews(self):
        for widget in self.preview_frame.winfo_children():
            widget.destroy()
        self.tk_images.clear()

    def show_images_row(self, pil_images: list[Image.Image], captions: list[str]):
        self.clear_previews()
        for im, cap in zip(pil_images, captions):
            col = tk.Frame(self.preview_frame)
            col.pack(side="left", padx=10)
            th = im.copy()
            th.thumbnail((120, 120))
            photo = ImageTk.PhotoImage(th)
            self.tk_images.append(photo)
            tk.Label(col, image=photo).pack()
            tk.Label(col, text=cap).pack()

    def on_load_images(self):
        try:
            num_classes = int(self.classes_entry.get().strip())
            if num_classes < 2:
                messagebox.showerror("Помилка", "Потрібно мінімум 2 класи.")
                return
        except ValueError:
            messagebox.showerror("Помилка", "Введіть ціле число класів.")
            return

        paths = filedialog.askopenfilenames(
            title="Оберіть файли зображень для класів (4 варіант)",
            filetypes=[("Зображення", "*.bmp *.jpg *.jpeg"), ("Усі файли", "*.*")]
        )
        if not paths:
            return

        if len(paths) != num_classes:
            messagebox.showerror(
                "Помилка кількості",
                f"Задано класів: {num_classes}, а обрано зображень: {len(paths)}."
            )
            return

        matrices = []
        sizes = []
        pil_orig = []
        captions = []

        for idx, p in enumerate(paths, start=1):
            try:
                mat, size = load_brightness_matrix(p)
                matrices.append(mat)
                sizes.append(size)
                pil_orig.append(Image.open(p).convert("RGB"))
                captions.append(f"Клас {idx}")
            except Exception as exc:
                messagebox.showerror("Помилка файлу", f"Не вдалося обробити {p}:\n{exc}")
                return

        if any(s != sizes[0] for s in sizes):
            messagebox.showerror(
                "Помилка розмірності",
                f"Зображення мають різні розміри: {sizes}."
            )
            return

        height, width = matrices[0].shape
        self.model = RecognitionSystem(m=num_classes, N=width, l=height)
        self.model.new_input_description(matrices)

        self.stats_label.config(
            text=(
                f"Класів (m): {self.model.m} | Ознак (N): {self.model.N} | "
                f"Реалізацій (l): {self.model.l} | Розмір: {width}x{height}"
            )
        )
        self.show_images_row(pil_orig, captions)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, "Зображення завантажено. Натисніть '2. Розрахувати SK та SK_PARA'.\n")

    def on_compute_sk(self):
        if self.model is None or not self.model.Y:
            messagebox.showwarning("Увага", "Спочатку завантажте зображення.")
            return

        try:
            base_class = int(self.base_entry.get().strip())
            step_kd = int(self.delta_entry.get().strip())
            sk, sk_para = self.model.teach(base_class=base_class, step_kd=step_kd)
        except Exception as exc:
            messagebox.showerror("Помилка", str(exc))
            return

        curr_idx = self.model.base - 1
        neighbor_idx = self.model.PARA[curr_idx]

        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(
            tk.END,
            f"Поточний клас: {curr_idx + 1} | Найближчий сусідній клас: {neighbor_idx + 1} | delta = {self.model.step_KD}\n\n"
            f"--- Завдання 1: Масив SK[1..2, 1..{self.model.N}] ---\n"
            f"SK[1, 1..N] (від центру класу {curr_idx + 1} до його реалізацій): {sk[0]}\n"
            f"SK[2, 1..N] (від центру класу {curr_idx + 1} до реалізацій сусіда {neighbor_idx + 1}): {sk[1]}\n\n"
            f"--- Завдання 2: Масив SK_PARA[1..2, 1..{self.model.N}] (поточний = сусід {neighbor_idx + 1}) ---\n"
            f"SK_PARA[1, 1..N] (від центру класу {neighbor_idx + 1} до його реалізацій): {sk_para[0]}\n"
            f"SK_PARA[2, 1..N] (від центру класу {neighbor_idx + 1} до реалізацій класу {curr_idx + 1}): {sk_para[1]}\n"
        )

    def on_show_sk_map(self):
        if self.model is None or not self.model.isteached:
            messagebox.showwarning("Увага", "Спочатку виконайте крок 2 (SK та SK_PARA).")
            return

        curr_idx = self.model.base - 1
        neighbor_idx = self.model.PARA[curr_idx]
        (d_c_c, d_c_n), (d_n_c, d_n_n) = self.model.sample_distances_to_centers(curr_idx, neighbor_idx)

        win = tk.Toplevel(self.root)
        win.title(f"SK_MAP: Клас {curr_idx + 1} та сусідній Клас {neighbor_idx + 1}")

        w, h = 780, 440
        pad_x, pad_top, pad_bot = 80, 60, 70
        canvas = tk.Canvas(win, width=w, height=h, bg="white")
        canvas.pack(padx=10, pady=10)

        x_left = pad_x + 40
        x_right = w - pad_x - 40
        y_axis = pad_top + 60

        # Горизонтальна пряма з центрами двох класів
        canvas.create_line(x_left, y_axis, x_right, y_axis, fill="#333333", width=2)

        canvas.create_oval(x_left - 7, y_axis - 7, x_left + 7, y_axis + 7, fill="blue", outline="black")
        canvas.create_text(x_left, y_axis - 22, text=f"Центр класу {curr_idx + 1}", fill="blue", font=("Arial", 9, "bold"))

        canvas.create_oval(x_right - 7, y_axis - 7, x_right + 7, y_axis + 7, fill="red", outline="black")
        canvas.create_text(x_right, y_axis - 22, text=f"Центр класу {neighbor_idx + 1}", fill="red", font=("Arial", 9, "bold"))

        # Горизонтальна координата реалізації за відносною близькістю до двох центрів:
        # ratio = d_to_curr / (d_to_curr + d_to_neighbor) -> 0 біля поточного центру, 1 біля сусіднього
        def horiz_pos(d_curr: np.ndarray, d_neigh: np.ndarray) -> np.ndarray:
            denom = d_curr + d_neigh
            ratio = np.where(denom > 0, d_curr / np.maximum(denom, 1e-9), 0.5)
            return x_left + ratio * (x_right - x_left)

        hx_curr = horiz_pos(d_c_c, d_c_n)
        hx_neigh = horiz_pos(d_n_c, d_n_n)

        # Вертикальна координата без неоднозначності:
        # лінійний розподіл уздовж вертикальної зони (уникає накладання та неоднозначності знака)
        plot_bottom = h - pad_bot
        plot_height = max(40, plot_bottom - (y_axis + 25))

        def vert_positions(count: int) -> np.ndarray:
            if count <= 1:
                return np.array([y_axis + 25 + plot_height / 2], dtype=np.float64)
            return y_axis + 25 + np.linspace(0, plot_height, count)

        vy_curr = vert_positions(len(hx_curr))
        vy_neigh = vert_positions(len(hx_neigh))

        # Малюємо реалізації поточного класу (сині) та сусіднього класу (помаранчеві/червоні)
        for px, py in zip(hx_curr, vy_curr):
            canvas.create_oval(px - 2.5, py - 2.5, px + 2.5, py + 2.5, fill="#1f77b4", outline="")

        for px, py in zip(hx_neigh, vy_neigh):
            canvas.create_oval(px - 2.5, py - 2.5, px + 2.5, py + 2.5, fill="#d62728", outline="")

        # Легенда
        canvas.create_oval(pad_x, 22, pad_x + 8, 30, fill="#1f77b4", outline="")
        canvas.create_text(pad_x + 14, 26, text=f"Реалізації класу {curr_idx + 1}", anchor="w", font=("Arial", 8))

        canvas.create_oval(pad_x + 180, 22, pad_x + 188, 30, fill="#d62728", outline="")
        canvas.create_text(pad_x + 194, 26, text=f"Реалізації класу {neighbor_idx + 1}", anchor="w", font=("Arial", 8))

        canvas.create_text(
            w / 2,
            h - 20,
            text="Горизонтальна вісь: положення між центрами класів; вертикальна вісь: індекс реалізації (без неоднозначності)",
            font=("Arial", 8)
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = Lab14Window(root)
    root.mainloop()