import os
import json
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
import pandas as pd
import numpy as np

from level3 import ScoutInferenceEngine

# Initialize the Scout Engine
print("🚀 Initializing AI Scout Data for Web Dashboard...")
engine = ScoutInferenceEngine()
df_all = engine.df_evaluated

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Scout PL | Player Valuation Dashboard</title>
    <!-- Tailwind CSS -->
    <script src="https://cdn.tailwindcss.com"></script>
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        body { font-family: 'Inter', sans-serif; background-color: #0d0f17; color: #f1f5f9; }
        .pl-purple { background-color: #38003C; }
        .pl-green { color: #00FF87; }
        .border-pl-green { border-color: #00FF87; }
        .bg-card { background-color: #161b26; }
        .bg-card-hover:hover { background-color: #1e2535; }
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: #11141e; }
        ::-webkit-scrollbar-thumb { background: #2d3748; border-radius: 4px; }
    </style>
</head>
<body class="min-h-screen flex flex-col">

    <!-- Top Navigation Bar -->
    <nav class="pl-purple border-b border-purple-900 px-6 py-4 flex items-center justify-between sticky top-0 z-50 shadow-lg">
        <div class="flex items-center space-x-3">
            <span class="text-3xl">⚽</span>
            <div>
                <h1 class="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                    AI SCOUT <span class="text-xs bg-[#00FF87] text-[#38003C] font-extrabold px-2 py-0.5 rounded-full">PREMIER LEAGUE</span>
                </h1>
                <p class="text-xs text-purple-200">Custom ML Valuation & Tactical Replacement Center</p>
            </div>
        </div>
        <div class="flex items-center space-x-4">
            <div class="text-right text-xs">
                <span class="text-gray-400">Model:</span> <span class="font-semibold text-white">XGBoost Regressor</span><br>
                <span class="text-gray-400">Total Players:</span> <span class="font-bold text-[#00FF87]" id="navTotalPlayers">--</span>
            </div>
        </div>
    </nav>

    <!-- Main Container -->
    <div class="flex-1 max-w-7xl w-full mx-auto p-6 space-y-6">

        <!-- Executive KPI Cards -->
        <div class="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div class="bg-card p-5 rounded-xl border border-gray-800 shadow-sm">
                <p class="text-xs font-medium text-gray-400 uppercase tracking-wider">Total Qualified Players</p>
                <h3 class="text-2xl font-bold mt-1 text-white" id="kpiTotal">--</h3>
                <p class="text-xs text-gray-500 mt-1">≥ 180 mins played</p>
            </div>
            <div class="bg-card p-5 rounded-xl border border-green-900/40 shadow-sm relative overflow-hidden">
                <div class="absolute right-3 top-3 text-2xl opacity-20 text-emerald-400">💎</div>
                <p class="text-xs font-medium text-emerald-400 uppercase tracking-wider">Undervalued Bargains</p>
                <h3 class="text-2xl font-bold mt-1 text-emerald-400" id="kpiBargains">--</h3>
                <p class="text-xs text-emerald-500/80 mt-1">Gap ≥ +€0.30M</p>
            </div>
            <div class="bg-card p-5 rounded-xl border border-gray-800 shadow-sm">
                <p class="text-xs font-medium text-gray-400 uppercase tracking-wider">Average Market Price</p>
                <h3 class="text-2xl font-bold mt-1 text-white" id="kpiAvgPrice">--</h3>
                <p class="text-xs text-gray-500 mt-1">League Transfer Ask</p>
            </div>
            <div class="bg-card p-5 rounded-xl border border-gray-800 shadow-sm">
                <p class="text-xs font-medium text-gray-400 uppercase tracking-wider">Average AI Fair Value</p>
                <h3 class="text-2xl font-bold mt-1 text-[#00FF87]" id="kpiAvgFair">--</h3>
                <p class="text-xs text-gray-500 mt-1">Model Stat Valuation</p>
            </div>
        </div>

        <!-- Filter Bar -->
        <div class="bg-card p-5 rounded-xl border border-gray-800 space-y-4">
            <div class="flex flex-wrap items-center justify-between gap-4">
                <div class="flex-1 min-w-[240px]">
                    <label class="text-xs font-semibold text-gray-400 uppercase tracking-wider block mb-1">Search Player</label>
                    <input type="text" id="searchInput" placeholder="Type player name (e.g. Saka, Rice, Pedro)..."
                        class="w-full bg-[#0d0f17] border border-gray-700 rounded-lg px-4 py-2 text-sm text-white focus:outline-none focus:border-[#00FF87]">
                </div>
                <div class="w-40">
                    <label class="text-xs font-semibold text-gray-400 uppercase tracking-wider block mb-1">Position</label>
                    <select id="posSelect" class="w-full bg-[#0d0f17] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-[#00FF87]">
                        <option value="All">All Positions</option>
                        <option value="FWD">Forwards (FWD)</option>
                        <option value="MID">Midfielders (MID)</option>
                        <option value="DEF">Defenders (DEF)</option>
                        <option value="GK">Goalkeepers (GK)</option>
                    </select>
                </div>
                <div class="w-48">
                    <label class="text-xs font-semibold text-gray-400 uppercase tracking-wider block mb-1">Max Price: <span id="budgetLabel" class="text-[#00FF87]">€16M</span></label>
                    <input type="range" id="budgetRange" min="2" max="16" step="0.5" value="16"
                        class="w-full accent-[#00FF87] cursor-pointer">
                </div>
                <div class="w-44">
                    <label class="text-xs font-semibold text-gray-400 uppercase tracking-wider block mb-1">Min Minutes: <span id="minLabel" class="text-white">300</span></label>
                    <input type="range" id="minRange" min="180" max="3000" step="90" value="300"
                        class="w-full accent-purple-500 cursor-pointer">
                </div>
            </div>
        </div>

        <!-- Navigation Tabs -->
        <div class="flex border-b border-gray-800 space-x-6 text-sm font-medium">
            <button onclick="switchTab('radar')" id="tabBtn-radar" class="pb-3 border-b-2 border-[#00FF87] text-[#00FF87]">
                💎 Market Radar & Ledger
            </button>
            <button onclick="switchTab('dossier')" id="tabBtn-dossier" class="pb-3 border-b-2 border-transparent text-gray-400 hover:text-gray-200">
                🔍 Player Scouting Dossier
            </button>
            <button onclick="switchTab('replacements')" id="tabBtn-replacements" class="pb-3 border-b-2 border-transparent text-gray-400 hover:text-gray-200">
                🔄 Tactical Replacement Finder
            </button>
        </div>

        <!-- TAB 1: RADAR & LEDGER -->
        <div id="tab-radar" class="space-y-6">
            <!-- Chart Container -->
            <div class="bg-card p-5 rounded-xl border border-gray-800">
                <div class="flex items-center justify-between mb-4">
                    <div>
                        <h3 class="text-base font-semibold text-white">Valuation Discrepancy Scatter Plot</h3>
                        <p class="text-xs text-gray-400">Green circles above the dashed 45° line indicate performance output outstripping market cost.</p>
                    </div>
                </div>
                <div class="h-80 w-full relative">
                    <canvas id="scatterChart"></canvas>
                </div>
            </div>

            <!-- Table Container -->
            <div class="bg-card rounded-xl border border-gray-800 overflow-hidden">
                <div class="p-4 border-b border-gray-800 flex items-center justify-between">
                    <h3 class="text-sm font-semibold text-white">Player Valuation Roster (<span id="tableCount">0</span> players)</h3>
                    <button onclick="downloadCSV()" class="text-xs bg-gray-800 hover:bg-gray-700 text-gray-200 px-3 py-1.5 rounded-lg border border-gray-700 flex items-center gap-1.5 transition">
                        <span>📥</span> Export CSV
                    </button>
                </div>
                <div class="overflow-x-auto max-h-96">
                    <table class="w-full text-left text-xs">
                        <thead class="bg-[#11141e] text-gray-400 uppercase font-semibold tracking-wider sticky top-0">
                            <tr>
                                <th class="p-3">Player</th>
                                <th class="p-3">Club</th>
                                <th class="p-3">Pos</th>
                                <th class="p-3">Actual Price</th>
                                <th class="p-3">AI Fair Value</th>
                                <th class="p-3">Gap (€M)</th>
                                <th class="p-3">ROI Index</th>
                                <th class="p-3">Verdict</th>
                                <th class="p-3 text-center">Action</th>
                            </tr>
                        </thead>
                        <tbody id="playerTableBody" class="divide-y divide-gray-800">
                            <!-- Populated dynamically via JS -->
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <!-- TAB 2: DOSSIER -->
        <div id="tab-dossier" class="hidden space-y-6">
            <div class="bg-card p-6 rounded-xl border border-gray-800">
                <div class="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-gray-800 pb-5">
                    <div>
                        <label class="text-xs font-semibold text-gray-400 uppercase block mb-1">Select Player to Inspect</label>
                        <select id="dossierSelect" onchange="renderDossier(this.value)" class="bg-[#0d0f17] border border-gray-700 rounded-lg px-4 py-2 text-sm text-white focus:outline-none focus:border-[#00FF87] min-w-[280px]">
                            <!-- Populated via JS -->
                        </select>
                    </div>
                    <div id="dossierBadge" class="self-start md:self-auto">
                        <!-- Badge dynamically rendered -->
                    </div>
                </div>

                <div class="grid grid-cols-1 md:grid-cols-3 gap-6 pt-6">
                    <!-- Left: Financial Card -->
                    <div class="space-y-4">
                        <h4 class="text-xs font-bold text-gray-400 uppercase tracking-wider">Financial Breakdown</h4>
                        <div class="bg-[#0d0f17] p-4 rounded-lg border border-gray-800 space-y-3">
                            <div class="flex justify-between text-xs">
                                <span class="text-gray-400">Current Club Ask:</span>
                                <span class="font-bold text-white" id="dossierActual">--</span>
                            </div>
                            <div class="flex justify-between text-xs">
                                <span class="text-gray-400">AI Estimated Fair Value:</span>
                                <span class="font-bold text-[#00FF87]" id="dossierFair">--</span>
                            </div>
                            <div class="flex justify-between text-xs">
                                <span class="text-gray-400">Valuation Margin:</span>
                                <span class="font-bold" id="dossierGap">--</span>
                            </div>
                            <div class="flex justify-between text-xs border-t border-gray-800 pt-2">
                                <span class="text-gray-400">Value Efficiency (ROI):</span>
                                <span class="font-bold text-yellow-400" id="dossierROI">--</span>
                            </div>
                        </div>

                        <h4 class="text-xs font-bold text-gray-400 uppercase tracking-wider pt-2">Playing Profile</h4>
                        <div class="bg-[#0d0f17] p-4 rounded-lg border border-gray-800 grid grid-cols-2 gap-3 text-xs">
                            <div><span class="text-gray-500">Minutes:</span> <span class="font-semibold text-white block" id="dossierMin">--</span></div>
                            <div><span class="text-gray-500">Goals/90:</span> <span class="font-semibold text-white block" id="dossierG90">--</span></div>
                            <div><span class="text-gray-500">xG/90:</span> <span class="font-semibold text-white block" id="dossierXG90">--</span></div>
                            <div><span class="text-gray-500">Assists/90:</span> <span class="font-semibold text-white block" id="dossierA90">--</span></div>
                            <div><span class="text-gray-500">xA/90:</span> <span class="font-semibold text-white block" id="dossierXA90">--</span></div>
                            <div><span class="text-gray-500">xGI/90:</span> <span class="font-semibold text-[#00FF87] block" id="dossierXGI90">--</span></div>
                        </div>
                    </div>

                    <!-- Right: Radar Spider Chart -->
                    <div class="md:col-span-2 bg-[#0d0f17] p-5 rounded-lg border border-gray-800 flex flex-col items-center justify-center">
                        <h4 class="text-xs font-bold text-gray-400 uppercase tracking-wider self-start mb-2">Tactical Attribute Radar</h4>
                        <div class="w-full max-w-sm h-72">
                            <canvas id="radarChart"></canvas>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- TAB 3: REPLACEMENTS -->
        <div id="tab-replacements" class="hidden space-y-6">
            <div class="bg-card p-6 rounded-xl border border-gray-800 space-y-4">
                <div>
                    <h3 class="text-base font-semibold text-white">Tactical Moneyball Replacement Finder</h3>
                    <p class="text-xs text-gray-400">Find players matching a target's on-pitch playing style at a lower transfer price using Cosine Similarity.</p>
                </div>
                <div class="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
                    <div>
                        <label class="text-xs font-semibold text-gray-400 uppercase block mb-1">Player to Replace</label>
                        <select id="repTargetSelect" class="w-full bg-[#0d0f17] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-[#00FF87]">
                            <!-- Populated via JS -->
                        </select>
                    </div>
                    <div>
                        <label class="text-xs font-semibold text-gray-400 uppercase block mb-1">Max Transfer Budget (€M)</label>
                        <input type="number" id="repBudgetInput" value="8.0" min="2" max="25" step="0.5"
                            class="w-full bg-[#0d0f17] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-[#00FF87]">
                    </div>
                    <div class="flex items-end">
                        <button onclick="findReplacements()" class="w-full bg-[#00FF87] hover:bg-emerald-400 text-[#38003C] font-bold text-sm py-2 px-4 rounded-lg transition">
                            ⚡ Discover Alternatives
                        </button>
                    </div>
                </div>
            </div>

            <!-- Replacement Results Cards -->
            <div id="repResultsGrid" class="grid grid-cols-1 md:grid-cols-3 gap-4">
                <!-- Rendered dynamically -->
            </div>
        </div>

    </div>

    <!-- Scripting -->
    <script>
        let allPlayers = [];
        let scatterChartInstance = null;
        let radarChartInstance = null;

        // Fetch initial data from Python API
        async function init() {
            try {
                const res = await fetch('/api/players');
                allPlayers = await res.json();
                document.getElementById('navTotalPlayers').innerText = allPlayers.length;
                document.getElementById('kpiTotal').innerText = allPlayers.length;

                // KPI calculations
                const bargains = allPlayers.filter(p => p.valuation_gap >= 0.30).length;
                document.getElementById('kpiBargains').innerText = bargains;

                const avgPrice = (allPlayers.reduce((acc, p) => acc + p.actual_market_value, 0) / allPlayers.length).toFixed(2);
                document.getElementById('kpiAvgPrice').innerText = '€' + avgPrice + 'M';

                const avgFair = (allPlayers.reduce((acc, p) => acc + p.predicted_value, 0) / allPlayers.length).toFixed(2);
                document.getElementById('kpiAvgFair').innerText = '€' + avgFair + 'M';

                // Populate selects
                const dossierSel = document.getElementById('dossierSelect');
                const repSel = document.getElementById('repTargetSelect');
                allPlayers.sort((a,b) => a.player_name.localeCompare(b.player_name)).forEach(p => {
                    const opt1 = new Option(`${p.player_name} (${p.club} - ${p.position})`, p.player_name);
                    const opt2 = new Option(`${p.player_name} (${p.club} - €${p.actual_market_value}M)`, p.player_name);
                    dossierSel.add(opt1);
                    repSel.add(opt2);
                });

                // Default selection
                if (allPlayers.some(p => p.player_name === "Bukayo Saka")) {
                    repSel.value = "Bukayo Saka";
                    dossierSel.value = "Bukayo Saka";
                }

                // Initial render
                applyFilters();
                renderDossier(dossierSel.value);
            } catch (err) {
                console.error("Failed to load player data:", err);
            }
        }

        // Filter Logic
        function applyFilters() {
            const search = document.getElementById('searchInput').value.toLowerCase();
            const pos = document.getElementById('posSelect').value;
            const maxBudget = parseFloat(document.getElementById('budgetRange').value);
            const minMins = parseInt(document.getElementById('minRange').value);

            document.getElementById('budgetLabel').innerText = '€' + maxBudget + 'M';
            document.getElementById('minLabel').innerText = minMins;

            const filtered = allPlayers.filter(p => {
                const matchName = p.player_name.toLowerCase().includes(search) || p.club.toLowerCase().includes(search);
                const matchPos = (pos === 'All') || (p.position === pos);
                const matchPrice = p.actual_market_value <= maxBudget;
                const matchMin = p.minutes_played >= minMins;
                return matchName && matchPos && matchPrice && matchMin;
            });

            document.getElementById('tableCount').innerText = filtered.length;
            renderTable(filtered);
            renderScatter(filtered);
        }

        // Table Render
        function renderTable(data) {
            const tbody = document.getElementById('playerTableBody');
            tbody.innerHTML = '';

            data.slice(0, 100).forEach(p => {
                let badgeClass = 'bg-gray-800 text-gray-300';
                if (p.valuation_gap >= 0.70) badgeClass = 'bg-emerald-950 text-emerald-300 border border-emerald-800';
                else if (p.valuation_gap >= 0.30) badgeClass = 'bg-green-950 text-green-300 border border-green-800';
                else if (p.valuation_gap <= -0.70) badgeClass = 'bg-red-950 text-red-300 border border-red-800';
                else if (p.valuation_gap <= -0.30) badgeClass = 'bg-amber-950 text-amber-300 border border-amber-800';

                const tr = document.createElement('tr');
                tr.className = "bg-card-hover border-b border-gray-800 transition";
                tr.innerHTML = `
                    <td class="p-3 font-medium text-white">${p.player_name}</td>
                    <td class="p-3 text-gray-400">${p.club}</td>
                    <td class="p-3"><span class="px-2 py-0.5 rounded text-[10px] font-bold bg-gray-800 text-gray-300">${p.position}</span></td>
                    <td class="p-3 font-semibold text-gray-200">€${p.actual_market_value.toFixed(2)}M</td>
                    <td class="p-3 font-bold text-[#00FF87]">€${p.predicted_value.toFixed(2)}M</td>
                    <td class="p-3 font-bold ${p.valuation_gap >= 0 ? 'text-emerald-400' : 'text-red-400'}">${p.valuation_gap >= 0 ? '+' : ''}€${p.valuation_gap.toFixed(2)}M</td>
                    <td class="p-3 font-mono text-gray-300">${p.roi_index}%</td>
                    <td class="p-3"><span class="px-2.5 py-1 rounded-full text-[11px] font-semibold ${badgeClass}">${p.scout_verdict}</span></td>
                    <td class="p-3 text-center">
                        <button onclick="inspectFromTable('${p.player_name.replace(/'/g, "\\\\'")}')" class="text-xs bg-[#38003C] hover:bg-purple-900 text-purple-200 px-2 py-1 rounded border border-purple-700">Dossier</button>
                    </td>
                `;
                tbody.appendChild(tr);
            });
        }

        // Scatter Chart Render
        function renderScatter(data) {
            const ctx = document.getElementById('scatterChart').getContext('2d');
            if (scatterChartInstance) scatterChartInstance.destroy();

            const points = data.map(p => ({
                x: p.actual_market_value,
                y: p.predicted_value,
                name: p.player_name,
                gap: p.valuation_gap,
                pos: p.position
            }));

            scatterChartInstance = new Chart(ctx, {
                type: 'scatter',
                data: {
                    datasets: [{
                        label: 'Players',
                        data: points,
                        backgroundColor: points.map(p => p.gap >= 0.3 ? '#00FF87' : (p.gap <= -0.3 ? '#EF4444' : '#60A5FA')),
                        pointRadius: 5,
                        pointHoverRadius: 7
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        tooltip: {
                            callbacks: {
                                label: ctx => `${ctx.raw.name} (${ctx.raw.pos}): Actual €${ctx.raw.x.toFixed(2)}M | Fair €${ctx.raw.y.toFixed(2)}M (Gap: €${ctx.raw.gap > 0 ? '+' : ''}${ctx.raw.gap.toFixed(2)}M)`
                            }
                        },
                        legend: { display: false }
                    },
                    scales: {
                        x: { title: { display: true, text: 'Actual Market Value (€M)', color: '#94a3b8' }, grid: { color: '#1e293b' }, ticks: { color: '#94a3b8' } },
                        y: { title: { display: true, text: 'Model Fair Value (€M)', color: '#94a3b8' }, grid: { color: '#1e293b' }, ticks: { color: '#94a3b8' } }
                    }
                }
            });
        }

        // Dossier Render
        function renderDossier(playerName) {
            const p = allPlayers.find(item => item.player_name === playerName);
            if (!p) return;

            document.getElementById('dossierActual').innerText = '€' + p.actual_market_value.toFixed(2) + 'M';
            document.getElementById('dossierFair').innerText = '€' + p.predicted_value.toFixed(2) + 'M';
            const gapEl = document.getElementById('dossierGap');
            gapEl.innerText = (p.valuation_gap >= 0 ? '+' : '') + '€' + p.valuation_gap.toFixed(2) + 'M';
            gapEl.className = 'font-bold ' + (p.valuation_gap >= 0 ? 'text-emerald-400' : 'text-red-400');
            document.getElementById('dossierROI').innerText = p.roi_index + '%';

            document.getElementById('dossierMin').innerText = Math.round(p.minutes_played) + ' mins';
            document.getElementById('dossierG90').innerText = (p.goals_per_90 || 0).toFixed(2);
            document.getElementById('dossierXG90').innerText = (p.expected_goals_per_90 || 0).toFixed(2);
            document.getElementById('dossierA90').innerText = (p.assists_per_90 || 0).toFixed(2);
            document.getElementById('dossierXA90').innerText = (p.expected_assists_per_90 || 0).toFixed(2);
            document.getElementById('dossierXGI90').innerText = (p.contributions_per_90 || 0).toFixed(2);

            document.getElementById('dossierBadge').innerHTML = `<span class="px-3 py-1.5 rounded-lg text-xs font-bold bg-[#38003C] text-purple-200 border border-purple-700">${p.scout_verdict}</span>`;

            // Radar Chart
            const ctx = document.getElementById('radarChart').getContext('2d');
            if (radarChartInstance) radarChartInstance.destroy();

            radarChartInstance = new Chart(ctx, {
                type: 'radar',
                data: {
                    labels: ['xG / 90', 'xA / 90', 'xGI / 90', 'Tackles / 90', 'Goals / 90', 'Assists / 90'],
                    datasets: [{
                        label: p.player_name,
                        data: [
                            p.expected_goals_per_90 || 0,
                            p.expected_assists_per_90 || 0,
                            p.contributions_per_90 || 0,
                            p.tackles_per_90 || 0,
                            p.goals_per_90 || 0,
                            p.assists_per_90 || 0
                        ],
                        backgroundColor: 'rgba(0, 255, 135, 0.25)',
                        borderColor: '#00FF87',
                        pointBackgroundColor: '#00FF87',
                        borderWidth: 2
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        r: {
                            angleLines: { color: '#334155' },
                            grid: { color: '#1e293b' },
                            pointLabels: { color: '#cbd5e1', font: { size: 10 } },
                            ticks: { display: false }
                        }
                    },
                    plugins: { legend: { display: false } }
                }
            });
        }

        // Replacement Search Call
        async function findReplacements() {
            const target = document.getElementById('repTargetSelect').value;
            const budget = document.getElementById('repBudgetInput').value;
            const grid = document.getElementById('repResultsGrid');
            grid.innerHTML = '<div class="col-span-3 text-center text-gray-400 py-6">⚡ Running Tactical Vector Matching...</div>';

            try {
                const res = await fetch(`/api/replacements?player=${encodeURIComponent(target)}&budget=${budget}`);
                const candidates = await res.json();
                grid.innerHTML = '';

                if (candidates.length === 0) {
                    grid.innerHTML = '<div class="col-span-3 text-center text-yellow-400 py-6">No matching alternatives found within budget.</div>';
                    return;
                }

                candidates.forEach(c => {
                    const card = document.createElement('div');
                    card.className = "bg-[#0d0f17] p-5 rounded-xl border border-gray-800 space-y-3 relative overflow-hidden";
                    card.innerHTML = `
                        <div class="flex justify-between items-start">
                            <div>
                                <h4 class="font-bold text-base text-white">${c.player_name}</h4>
                                <p class="text-xs text-gray-400">${c.club} &bull; ${c.position}</p>
                            </div>
                            <span class="text-xs bg-emerald-950 text-[#00FF87] border border-emerald-800 px-2.5 py-1 rounded-full font-bold">
                                ${c.similarity_pct}% MATCH
                            </span>
                        </div>
                        <div class="grid grid-cols-2 gap-2 text-xs border-t border-b border-gray-800 py-2.5">
                            <div><span class="text-gray-500">Actual Cost:</span> <span class="font-bold text-white block">€${c.actual_market_value.toFixed(2)}M</span></div>
                            <div><span class="text-gray-500">AI Fair Value:</span> <span class="font-bold text-[#00FF87] block">€${c.predicted_value.toFixed(2)}M</span></div>
                        </div>
                        <p class="text-xs font-semibold ${c.valuation_gap >= 0 ? 'text-emerald-400' : 'text-gray-400'}">
                            ${c.scout_verdict}
                        </p>
                    `;
                    grid.appendChild(card);
                });
            } catch (err) {
                grid.innerHTML = '<div class="col-span-3 text-center text-red-400 py-6">Error retrieving replacements.</div>';
            }
        }

        // Navigation
        function switchTab(tab) {
            ['radar', 'dossier', 'replacements'].forEach(t => {
                document.getElementById(`tab-${t}`).classList.add('hidden');
                document.getElementById(`tabBtn-${t}`).className = 'pb-3 border-b-2 border-transparent text-gray-400 hover:text-gray-200';
            });
            document.getElementById(`tab-${tab}`).classList.remove('hidden');
            document.getElementById(`tabBtn-${tab}`).className = 'pb-3 border-b-2 border-[#00FF87] text-[#00FF87]';
        }

        function inspectFromTable(name) {
            document.getElementById('dossierSelect').value = name;
            renderDossier(name);
            switchTab('dossier');
        }

        function downloadCSV() {
            window.location.href = '/api/export-csv';
        }

        // Event Listeners
        document.getElementById('searchInput').addEventListener('input', applyFilters);
        document.getElementById('posSelect').addEventListener('change', applyFilters);
        document.getElementById('budgetRange').addEventListener('input', applyFilters);
        document.getElementById('minRange').addEventListener('input', applyFilters);

        window.onload = init;
    </script>
</body>
</html>
"""

class ScoutRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        # 1. Serve HTML Frontend
        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode('utf-8'))
            return

        # 2. API: All Evaluated Players (JSON)
        elif path == "/api/players":
            records = df_all[[
                'player_name', 'club', 'position', 'actual_market_value',
                'predicted_value', 'valuation_gap', 'roi_index', 'scout_verdict',
                'minutes_played', 'contributions_per_90', 'goals_per_90',
                'expected_goals_per_90', 'assists_per_90', 'expected_assists_per_90',
                'tackles_per_90'
            ]].to_dict(orient="records")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(records).encode('utf-8'))
            return

        # 3. API: Moneyball Replacements
        elif path == "/api/replacements":
            target_player = query.get("player", ["Bukayo Saka"])[0]
            budget = float(query.get("budget", [8.0])[0])
            recs = engine.find_similar_players(target_player_name=target_player, budget=budget, top_n=3)

            if isinstance(recs, pd.DataFrame):
                data = recs.to_dict(orient="records")
            else:
                data = []

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode('utf-8'))
            return

        # 4. API: Export Full Report CSV
        elif path == "/api/export-csv":
            csv_data = df_all.to_csv(index=False).encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Disposition", "attachment; filename=scouted_players_report.csv")
            self.end_headers()
            self.wfile.write(csv_data)
            return

        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not Found")

def run_server(port=5000):
    server = HTTPServer(('127.0.0.1', port), ScoutRequestHandler)
    print("\n" + "="*70)
    print("🏆  AI SCOUT PREMIER LEAGUE - CUSTOM WEB DASHBOARD")
    print("="*70)
    print(f"  • Status : Running (Native Python HTTP Engine - No Streamlit)")
    print(f"  • Local  : http://localhost:{port}")
    print(f"  • API    : http://localhost:{port}/api/players")
    print("="*70)
    print("Press Ctrl+C to terminate the server.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server...")
        server.server_close()

if __name__ == "__main__":
    run_server(port=5000)

