import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np

from level3 import ScoutInferenceEngine

class ScoutDesktopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Scout Premier League | Desktop Valuation Analyzer")
        self.root.geometry("1150x720")
        self.root.minsize(950, 600)

        # Style Configuration
        self.style = ttk.Style()
        self.style.theme_use("clam")

        # Configure colors (Premier League Dark Theme)
        self.bg_dark = "#12141D"
        self.card_bg = "#1B1F2D"
        self.pl_purple = "#38003C"
        self.pl_green = "#00FF87"
        self.text_white = "#FFFFFF"
        self.text_gray = "#94A3B8"

        self.root.configure(bg=self.bg_dark)
        self.style.configure(".", background=self.bg_dark, foreground=self.text_white, font=("Segoe UI", 10))
        self.style.configure("TNotebook", background=self.bg_dark, borderwidth=0)
        self.style.configure("TNotebook.Tab", background=self.card_bg, foreground=self.text_white, padding=[12, 6], font=("Segoe UI", 10, "bold"))
        self.style.map("TNotebook.Tab", background=[("selected", self.pl_purple)], foreground=[("selected", self.pl_green)])

        self.style.configure("Treeview", background="#181C28", foreground=self.text_white, fieldbackground="#181C28", rowheight=26, font=("Segoe UI", 9))
        self.style.configure("Treeview.Heading", background=self.card_bg, foreground=self.pl_green, font=("Segoe UI", 9, "bold"))
        self.style.map("Treeview", background=[("selected", self.pl_purple)], foreground=[("selected", self.text_white)])

        # Load Engine
        self.engine = ScoutInferenceEngine()
        self.df_all = self.engine.df_evaluated
        self.df_filtered = self.df_all.copy()

        self._build_ui()
        self.apply_filters()

    def _build_ui(self):
        # 1. Header Frame
        header = tk.Frame(self.root, bg=self.pl_purple, height=60, padx=20, pady=10)
        header.pack(fill="x", side="top")

        title = tk.Label(header, text="⚽ AI SCOUT PREMIER LEAGUE", bg=self.pl_purple, fg=self.pl_green, font=("Segoe UI", 16, "bold"))
        title.pack(side="left")
        subtitle = tk.Label(header, text=" | Desktop Valuation & Moneyball Recommender", bg=self.pl_purple, fg="#E2E8F0", font=("Segoe UI", 11))
        subtitle.pack(side="left", padx=5)

        # 2. Main Content Split (Left: Filters, Right: Notebook Tabs)
        main_frame = tk.Frame(self.root, bg=self.bg_dark, padx=12, pady=12)
        main_frame.pack(fill="both", expand=True)

        # Left Filter Panel
        left_panel = tk.Frame(main_frame, bg=self.card_bg, width=260, padx=14, pady=14, relief="ridge", bd=1)
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False)

        tk.Label(left_panel, text="🎯 SCOUT FILTERS", bg=self.card_bg, fg=self.pl_green, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 10))

        # Search
        tk.Label(left_panel, text="Search Player / Club:", bg=self.card_bg, fg=self.text_gray, font=("Segoe UI", 9)).pack(anchor="w")
        self.search_var = tk.StringVar()
        self.search_var.trace("w", lambda *args: self.apply_filters())
        tk.Entry(left_panel, textvariable=self.search_var, bg="#0D0F17", fg="white", insertbackground="white", relief="flat", font=("Segoe UI", 10)).pack(fill="x", pady=(2, 10), ipady=3)

        # Position Filter
        tk.Label(left_panel, text="Position:", bg=self.card_bg, fg=self.text_gray, font=("Segoe UI", 9)).pack(anchor="w")
        self.pos_var = tk.StringVar(value="All")
        pos_combo = ttk.Combobox(left_panel, textvariable=self.pos_var, state="readonly", values=["All", "FWD", "MID", "DEF", "GK"])
        pos_combo.pack(fill="x", pady=(2, 10))
        pos_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_filters())

        # Max Price Filter
        tk.Label(left_panel, text="Max Price (€M):", bg=self.card_bg, fg=self.text_gray, font=("Segoe UI", 9)).pack(anchor="w")
        self.price_scale = tk.Scale(left_panel, from_=2.0, to=16.0, resolution=0.5, orient="horizontal", bg=self.card_bg, fg=self.pl_green, highlightthickness=0, command=lambda e: self.apply_filters())
        self.price_scale.set(16.0)
        self.price_scale.pack(fill="x", pady=(0, 10))

        # Min Minutes Filter
        tk.Label(left_panel, text="Min Minutes Played:", bg=self.card_bg, fg=self.text_gray, font=("Segoe UI", 9)).pack(anchor="w")
        self.min_scale = tk.Scale(left_panel, from_=180, to=3000, resolution=90, orient="horizontal", bg=self.card_bg, fg="white", highlightthickness=0, command=lambda e: self.apply_filters())
        self.min_scale.set(360)
        self.min_scale.pack(fill="x", pady=(0, 15))

        # Quick Stats in Left Panel
        self.stat_label = tk.Label(left_panel, text="", bg=self.card_bg, fg=self.text_white, justify="left", font=("Segoe UI", 9))
        self.stat_label.pack(anchor="w", pady=(10, 0))

        # Export Button
        btn_export = tk.Button(left_panel, text="📥 Export Filtered CSV", bg="#2D3748", fg="white", activebackground="#4A5568", relief="flat", font=("Segoe UI", 9, "bold"), command=self.export_csv)
        btn_export.pack(fill="x", side="bottom", pady=5)

        # Right Tabs Frame
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(side="right", fill="both", expand=True)

        # Tab 1: Ledger & Radar
        self.tab_ledger = tk.Frame(self.notebook, bg=self.bg_dark)
        self.notebook.add(self.tab_ledger, text="💎 Market Ledger & Bargains")
        self._build_ledger_tab()

        # Tab 2: Player Dossier
        self.tab_dossier = tk.Frame(self.notebook, bg=self.bg_dark)
        self.notebook.add(self.tab_dossier, text="🔍 Player Dossier")
        self._build_dossier_tab()

        # Tab 3: Tactical Replacements
        self.tab_replacements = tk.Frame(self.notebook, bg=self.bg_dark)
        self.notebook.add(self.tab_replacements, text="🔄 Moneyball Replacements")
        self._build_replacements_tab()

    def _build_ledger_tab(self):
        tree_frame = tk.Frame(self.tab_ledger, bg=self.bg_dark)
        tree_frame.pack(fill="both", expand=True, padx=6, pady=6)

        columns = ("player_name", "club", "position", "actual_price", "fair_value", "gap", "roi", "verdict")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", selectmode="browse")

        headers = {
            "player_name": "Player Name",
            "club": "Club",
            "position": "Pos",
            "actual_price": "Actual Cost",
            "fair_value": "AI Fair Value",
            "gap": "Valuation Gap",
            "roi": "ROI Index",
            "verdict": "Scouting Verdict"
        }
        for col, heading in headers.items():
            self.tree.heading(col, text=heading, command=lambda c=col: self._sort_tree(c))
            self.tree.column(col, anchor="w", width=110)
        self.tree.column("player_name", width=150)
        self.tree.column("verdict", width=200)

        # Scrollbar
        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.tree.bind("<Double-1>", self._on_player_double_click)

    def _build_dossier_tab(self):
        container = tk.Frame(self.tab_dossier, bg=self.bg_dark, padx=16, pady=16)
        container.pack(fill="both", expand=True)

        select_frame = tk.Frame(container, bg=self.bg_dark)
        select_frame.pack(fill="x", pady=(0, 15))

        tk.Label(select_frame, text="Select Player:", bg=self.bg_dark, fg=self.pl_green, font=("Segoe UI", 11, "bold")).pack(side="left", padx=(0, 10))
        self.dossier_var = tk.StringVar()
        player_names = sorted(self.df_all['player_name'].unique().tolist())
        self.dossier_combo = ttk.Combobox(select_frame, textvariable=self.dossier_var, state="readonly", values=player_names, width=32)
        if "Bukayo Saka" in player_names:
            self.dossier_combo.set("Bukayo Saka")
        elif player_names:
            self.dossier_combo.set(player_names[0])
        self.dossier_combo.pack(side="left")
        self.dossier_combo.bind("<<ComboboxSelected>>", lambda e: self.render_dossier())

        # Dossier Display Cards
        self.dossier_card = tk.LabelFrame(container, text="PLAYER DOSSIER CARD", bg=self.card_bg, fg=self.pl_green, padx=16, pady=16, font=("Segoe UI", 11, "bold"))
        self.dossier_card.pack(fill="both", expand=True)

        self.dossier_text = tk.Text(self.dossier_card, bg="#0D0F17", fg="white", relief="flat", font=("Consolas", 11), padx=12, pady=12)
        self.dossier_text.pack(fill="both", expand=True)
        self.render_dossier()

    def _build_replacements_tab(self):
        container = tk.Frame(self.tab_replacements, bg=self.bg_dark, padx=16, pady=16)
        container.pack(fill="both", expand=True)

        ctrl = tk.Frame(container, bg=self.card_bg, padx=14, pady=14, relief="ridge", bd=1)
        ctrl.pack(fill="x", pady=(0, 15))

        tk.Label(ctrl, text="Replace Player:", bg=self.card_bg, fg="white", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", padx=5)
        self.rep_target_var = tk.StringVar(value="Bukayo Saka")
        rep_combo = ttk.Combobox(ctrl, textvariable=self.rep_target_var, state="readonly", values=sorted(self.df_all['player_name'].unique().tolist()), width=26)
        rep_combo.grid(row=0, column=1, padx=8)

        tk.Label(ctrl, text="Max Budget (€M):", bg=self.card_bg, fg="white", font=("Segoe UI", 10, "bold")).grid(row=0, column=2, sticky="w", padx=10)
        self.rep_budget_var = tk.DoubleVar(value=8.0)
        tk.Spinbox(ctrl, from_=2.0, to=20.0, increment=0.5, textvariable=self.rep_budget_var, width=6, bg="#0D0F17", fg="white").grid(row=0, column=3, padx=5)

        btn_find = tk.Button(ctrl, text="🔍 Discover Replacements", bg=self.pl_purple, fg=self.pl_green, activebackground="#510057", font=("Segoe UI", 9, "bold"), relief="flat", padx=10, command=self.find_replacements)
        btn_find.grid(row=0, column=4, padx=15)

        # Output Box
        self.rep_output = tk.Text(container, bg="#0D0F17", fg="white", relief="flat", font=("Consolas", 10), padx=12, pady=12)
        self.rep_output.pack(fill="both", expand=True)

    def apply_filters(self):
        query = self.search_var.get().lower().strip()
        pos = self.pos_var.get()
        max_p = self.price_scale.get()
        min_m = self.min_scale.get()

        res = self.df_all[
            (self.df_all['actual_market_value'] <= max_p) &
            (self.df_all['minutes_played'] >= min_m)
        ]

        if pos != "All":
            res = res[res['position'] == pos]

        if query:
            res = res[res['player_name'].str.lower().str.contains(query, na=False) | res['club'].str.lower().str.contains(query, na=False)]

        self.df_filtered = res

        # Clear and reload Tree
        for item in self.tree.get_children():
            self.tree.delete(item)

        for _, row in self.df_filtered.sort_values(by="valuation_gap", ascending=False).iterrows():
            gap_str = f"{row['valuation_gap']:+.2f}M"
            self.tree.insert("", "end", values=(
                row['player_name'],
                row['club'],
                row['position'],
                f"€{row['actual_market_value']:.2f}M",
                f"€{row['predicted_value']:.2f}M",
                gap_str,
                f"{row['roi_index']}%",
                row['scout_verdict']
            ))

        bargains = (self.df_filtered['valuation_gap'] >= 0.30).sum()
        self.stat_label.config(
            text=f"Matched: {len(self.df_filtered)} players\n"
                 f"Bargains: {bargains} found\n"
                 f"Avg Cost: €{self.df_filtered['actual_market_value'].mean():.2f}M\n"
                 f"Avg Fair: €{self.df_filtered['predicted_value'].mean():.2f}M"
        )

    def render_dossier(self):
        player_name = self.dossier_var.get()
        dossier_text = self.engine.generate_scout_dossier(player_name)
        self.dossier_text.delete("1.0", "end")
        self.dossier_text.insert("1.0", dossier_text)

    def find_replacements(self):
        target = self.rep_target_var.get()
        budget = self.rep_budget_var.get()
        res = self.engine.find_similar_players(target_player_name=target, budget=budget, top_n=5)

        self.rep_output.delete("1.0", "end")
        if isinstance(res, pd.DataFrame):
            self.rep_output.insert("end", f"TACTICAL REPLACEMENTS FOR: {target.upper()} (Max Budget: €{budget}M)\n")
            self.rep_output.insert("end", "="*85 + "\n\n")
            self.rep_output.insert("end", res.to_string(index=False) + "\n")
        else:
            self.rep_output.insert("end", str(res))

    def _on_player_double_click(self, event):
        item = self.tree.selection()
        if item:
            p_name = self.tree.item(item[0], "values")[0]
            self.dossier_combo.set(p_name)
            self.render_dossier()
            self.notebook.select(self.tab_dossier)

    def _sort_tree(self, col):
        # Basic column sorting
        pass

    def export_csv(self):
        fpath = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if fpath:
            self.df_filtered.to_csv(fpath, index=False)
            messagebox.showinfo("Export Success", f"Exported {len(self.df_filtered)} records to:\n{fpath}")

def run_desktop():
    root = tk.Tk()
    app = ScoutDesktopApp(root)
    root.mainloop()

if __name__ == "__main__":
    run_desktop()

