# P005: Fabian Strategy — Asymmetric Attrition & Disruptive Innovation

[![PHSL Series](https://img.shields.io/badge/PHSL_Series-P005-1f4e5f.svg)](https://www.pystrategylab.com/freehistorysimulator)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](requirements.txt)
[![Framework](https://img.shields.io/badge/Mesa_2.2.1_%7C_Streamlit-FF4B4B.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**An Agent-Based Modeling (ABM) sandbox of Quintus Fabius Maximus's asymmetric war of attrition against Hannibal Barca—paired with a live MBA perspective toggle modeling how agile disruptors bleed high-burn-rate incumbents.**

> *"One man, by delaying, restored the state to us."*  
> — Quintus Ennius, on Quintus Fabius Maximus *Cunctator* (Second Punic War)

**Lab Portal:** [PHSL Free Historical Strategy Simulators](https://www.pystrategylab.com/freehistorysimulator)

---

## Overview

How does a weaker, agile actor defeat a vastly superior force without ever risking a decisive head-on clash?

In 217 BC, after Hannibal annihilated Roman armies in pitched battles, **Fabius Maximus** refused direct engagement—trading space for time while cutting supply lines and harassing Carthaginian flanks until expeditionary attrition broke Hannibal's momentum.

**P005: Fabianism** implements this asymmetric game in continuous 2D space using **Mesa (`ContinuousSpace`)** and **Streamlit**, with a **one-click Dual-Perspective Switch** that maps every agent, parameter, chart, and after-action report seamlessly between **Second Punic War History** and **MBA Disruptive Innovation**.

---

## Model Mechanics

```
            100 × 100 Continuous Space (Boundary-Clipped to [0, 99.9])
┌──────────────────────────────────────────────────────────────────────────────┐
│  1 Aggressor Agent (Red X · Hannibal / Incumbent · Initial Morale = 100.0)   │
│   • Pursues nearest Fabian at speed = 1.2                                    │
│   • Suffers constant logistics / burn-rate attrition (-decay_rate per step)  │
│                                                                              │
│  3 Fabian Agents (Blue O · Roman Detachments / Agile Disruptors)             │
│   ├─ Enemy Morale ≥ 30 (Attrition Phase):                                    │
│   │   • dist < safe_dist       ──▶ Evade at speed = 1.5 (outpaces 1.2)       │
│   │   • dist > safe_dist + 5   ──▶ Shadow / close in at speed = 1.0          │
│   │   • dist < 1.5 × safe_dist ──▶ Inflict flank drain (-harass_power)       │
│   └─ Enemy Morale < 30 (Counter-Attack Phase):                               │
│       • Reverse into pursuit at speed = 1.5 & deal 2× harass_power           │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Core White-Box Rules (`Feibianmethod.py`)

- **Asymmetric Mobility Differential**: `Aggressor` pursues at `speed = 1.2`, while `FabianAgent` evades at `speed = 1.5` whenever Euclidean distance drops below `safe_dist`. This speed asymmetry guarantees the defender avoids pitched battle until the attacker's balance sheet is exhausted.
- **Compounding Dual Drain**: Each step, the Aggressor loses both fixed structural overhead (`decay_rate`) and active proximity harassment (`harass_power` inside the `1.5 × safe_dist` engagement ring):
  $$\Delta \text{Morale}_t = -\text{decay\_rate} - \sum_{f \in \mathcal{N}(1.5\,d_{\text{safe}})} h_f, \qquad h_f = \begin{cases} 2 \cdot \text{harass\_power} & \text{if Morale} < 30 \\ \text{harass\_power} & \text{otherwise} \end{cases}$$
- **Automated Strategic Verdict**: At the end of `steps`, the app evaluates residual Aggressor morale/capital (`> 50` = incumbent/Hannibal holds dominance; `≤ 50` = Fabian attrition / disruptive erosion succeeds) and generates a tailored Historical or MBA after-action debrief.
- **Boundary Clipping**: Both `move_towards` and `move_away` clamp coordinates strictly to `[0, 99.9]` so agents remain bounded inside the arena.

---

## Historical × MBA Strategy Mapping

| Historical Strategy View | MBA Business View | Underlying Algorithmic Mechanism |
| :--- | :--- | :--- |
| **Hannibal's Expeditionary Army** | **Industry Incumbent Giant** | High initial strength (`100.0`), slower pursuit (`1.2`), fixed overhead drag |
| **Fabian Defense Detachments** | **Agile Market Disruptors** | Faster maneuvering (`1.5`), zero fixed decay, asymmetric flank attacks |
| **Army Morale & Provisions** | **Available Capital & Market Share** | Tracked live via Mesa `DataCollector` (`Morale/Capital`) |
| **Geographic Buffer Depth (`safe_dist`)** | **Blue-Ocean Isolation Zone** | Avoids head-on price wars inside the incumbent's core segment |
| **Logistics Pressure (`decay_rate`)** | **Organizational Burn Rate** | Fixed cost burden that bleeds the giant every quarter |
| **Guerrilla Harassment (`harass_power`)** | **Margin / Profit Erosion Power** | Targeted niche attacks that accelerate into full takeover below `30` |

---

## Parameters & Suggested Experiments

| Sidebar Control | Range (Default) | Strategic Meaning |
| :--- | :---: | :--- |
| **Buffer Depth / Blue-Ocean Zone** (`safe_dist`) | `5 – 30` (`15`) | Distance threshold at which Fabians disengage and kite the Aggressor |
| **Logistics Pressure / Burn Rate** (`decay_rate`) | `0.10 – 1.00` (`0.30`) | Structural per-step morale/capital bleed of the Aggressor |
| **Harassment / Margin Erosion** (`harass_power`) | `0.05 – 0.50` (`0.20`) | Asymmetric damage inflicted per Fabian agent within `1.5 × safe_dist` |
| **Simulation Cycles** (`steps`) | `50 – 300` (`150`) | Total campaign turns / business quarters |

**Recommended Counterfactual Runs:**
1. **Classic Fabian Attrition (`Buffer = 15, Decay = 0.30, Harass = 0.20, Steps = 150`)**: Watch Hannibal's morale erode steadily until crossing `30`, triggering the coordinated counter-attack collapse.
2. **Low-Overhead Incumbent (`Buffer = 15, Decay = 0.10, Harass = 0.05, Steps = 100`)**: A lean giant with low burn rate withstands weak niche harassment (`Final Morale > 50`).
3. **High-Burn Hyper-Disruption (`Buffer = 25, Decay = 0.70, Harass = 0.35, Steps = 150`)**: Wide blue-ocean isolation combined with heavy legacy overhead collapses the incumbent in a fraction of the horizon.

---

## Quick Start

### Prerequisites
- Python `3.9+`

### Installation & Run
```bash
git clone https://github.com/pystrategylab/Fabianism.git
cd Fabianism
pip install -r requirements.txt
streamlit run Feibianmethod.py
```

### Zero-Cold-Start Web Edition (`web/` — Cloudflare Pages Ready)
A pure client-side HTML/CSS/JS edition with 1:1 algorithmic parity to the Python source code is included under `web/` (zero backend, zero cold start):
```bash
python3 -m http.server 8080 --directory web
```
Deploy directly to **Cloudflare Pages** by connecting this repository and setting **Build output directory** to `web` (leave Build command empty), or launch via the unified [PHSL Simulators Portal](https://github.com/pystrategylab/phsl-simulators).

### Project Structure
```text
Fabianism/
├── Feibianmethod.py    # Mesa ContinuousSpace ABM + dual-perspective Streamlit UI
├── requirements.txt    # Python dependencies (streamlit, mesa==2.2.1, matplotlib, pandas, numpy)
├── packages.txt        # System font package for CJK chart rendering on Linux
├── web/                # Zero-cold-start static HTML/CSS/JS edition (Cloudflare Pages)
└── README.md           # Documentation
```

---

## PHSL Open-Source Series

Part of the **Python Historical Strategy Lab (PHSL)** computational strategy collection (*"Code is Inference. Bleed in the code, to survive in reality."*):

| Project | Repository | Historical Prototype | Strategic Theme |
| :--- | :--- | :--- | :--- |
| **P002** | [**seapower**](https://github.com/pystrategylab/seapower) | 1914 Anglo-German Naval Rivalry | Command of the Sea, Blockade & Overhead Drag |
| **P003** | [**landpower**](https://github.com/pystrategylab/landpower) | 1904 Trans-Siberian Railway | Heavy-Asset J-Curve & Interior Lines |
| **P004** | [**P004-The-Moat-Trap**](https://github.com/pystrategylab/P004-The-Moat-Trap) | 1940 Maginot Line & Ardennes | Static Moat Trap & Dynamic Capabilities |
| **P005** | [**Fabianism**](https://github.com/pystrategylab/Fabianism) *(this repo)* | Second Punic War (Fabius vs. Hannibal) | Asymmetric Attrition & Disruptive Innovation |
| **P006** | [**Gentactix**](https://github.com/pystrategylab/Gentactix) | Battle of Changping & Real GIS Maps | Multi-Model AI Wargame & Geometry Adjudication |
| **P008** | [**P008-Ming-Silver-Crisis**](https://github.com/pystrategylab/P008-Ming-Silver-Crisis) | 1627–1644 Late Ming Silver Crisis | Deflation Death Spiral & Liquidity Crunch |

---

## License

MIT License.  
Built by **Python Historical Strategy Lab (PHSL)** — [pystrategylab.com](https://www.pystrategylab.com) · [research@pystrategylab.com](mailto:research@pystrategylab.com)
